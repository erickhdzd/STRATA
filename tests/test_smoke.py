"""Fast checks of every module (about one minute on a laptop CPU).

Run from the project root (the project modules are imported from there):

    python -m unittest discover -s tests -v

or right-click the ``tests`` folder in PyCharm > Run (PyCharm puts the project
root on the path).  Tests that need PyTorch are skipped when it is not installed.
"""
from __future__ import annotations

import itertools
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config as cf
import data as dt
import engine as eg
import models as ml
import rag
import realdata
import reproduce
from simulator import (
    double_spend_success,
    eyal_sirer_revenue,
    sample_scenario,
    simulate,
)

ROOT = Path(__file__).resolve().parents[1]

TINY = cf.Profile("unittest", n_train=3, n_val=1, n_test=2, n_ood=1, n_seeds=1, epochs=1, length=192,
                  stride=8, bootstrap=20, rf_trees=10, hgb_iter=10, coverage=(8,), shots=(1,),
                  batch_size=64, memory_cap=500, n_normal=3)


class ConfigTest(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(cf.CLASSES), 11)
        self.assertEqual(len(cf.GLOBAL_FEATURES), 42)
        self.assertEqual(len(cf.NODE_FEATURES), 9)
        self.assertEqual(len(set(cf.TRAIN_SEEDS)), 15)
        self.assertEqual(cf.PROFILES["review"].n_seeds, 15)

    def test_early_task_hides_reorganisations(self):
        g_gen, _ = cf.feature_indices("general")
        g_early, _ = cf.feature_indices("early")
        hidden = {cf.GLOBAL_FEATURES[i] for i in set(g_gen) - set(g_early)}
        self.assertTrue(hidden)
        self.assertTrue(all("reorg" in n or n == "blocks_removed" for n in hidden), hidden)

    def test_paths_are_inside_the_project(self):
        for p in (cf.FIG_DIR, cf.TAB_DIR, cf.CSV_DIR, cf.CACHE_DIR, cf.KB_PATH):
            self.assertEqual(p.parent, ROOT)


class RevisionTest(unittest.TestCase):
    def test_monitor_and_nuisance_independence(self):
        from simulator import Simulation
        for seed in range(3):
            normal = sample_scenario("NORMAL", seed, length=192)
            attack = sample_scenario("ECL", seed, length=192)
            self.assertEqual(normal["benign"], attack["benign"])
            self.assertNotIn("force_monitor", attack["attack"])
            np.testing.assert_array_equal(Simulation(normal).mon, Simulation(attack).mon)
            fewer = dict(attack, n_mon=4)
            self.assertTrue(set(Simulation(fewer).mon) <= set(Simulation(attack).mon))

    def test_centered_bootstrap_never_zero(self):
        import report
        self.assertEqual(report._bootstrap_p(np.ones(99), 1.0), 0.01)
        self.assertEqual(report._bootstrap_p(np.zeros(99), 0.0), 1.0)

    def test_alarm_ties_respect_budget(self):
        p = np.zeros((100, cf.N_CLASSES), dtype=np.float32)
        p[:, 0] = .5
        p[:, 1] = .5
        threshold = eg.alarm_threshold(p, np.zeros(100, dtype=int), .01)
        self.assertLessEqual(np.mean(eg.attack_score(p) >= threshold), .01)

    def test_observer_spread(self):
        scn = sample_scenario("NORMAL", 21, length=192)
        scn.update(headers=True)
        h = simulate(scn)["headers"]
        for a, spread, count in zip(h["observer_arrivals"], h["observer_spread"], h["observer_count"]):
            finite = a[np.isfinite(a)]
            self.assertEqual(len(finite), count)
            if len(finite):
                self.assertAlmostEqual(float(np.ptp(finite)), spread)


class ClosedFormTest(unittest.TestCase):
    def test_selfish_mining_threshold(self):
        # with gamma = 0 selfish mining pays exactly its fair share at alpha = 1/3
        self.assertAlmostEqual(float(eyal_sirer_revenue(1 / 3, 0.0)), float(1 / 3), places=9)
        self.assertLess(eyal_sirer_revenue(0.25, 0.0), 0.25)
        self.assertGreater(eyal_sirer_revenue(0.25, 1.0), 0.25)

    def test_double_spend_probability(self):
        p = [double_spend_success(0.2, z) for z in range(1, 8)]
        self.assertTrue(all(0.0 < b < a < 1.0 for a, b in itertools.pairwise(p)))
        self.assertEqual(double_spend_success(0.55, 6), 1.0)
        self.assertLess(float(double_spend_success(0.2, 4, give_up=6)),
                        float(double_spend_success(0.2, 4)))


class SimulatorTest(unittest.TestCase):
    def test_same_seed_same_trajectory(self):
        a = simulate(sample_scenario("SM", 123, length=192))
        b = simulate(sample_scenario("SM", 123, length=192))
        for key in ("G", "X", "adj", "mask", "y", "node_y"):
            np.testing.assert_array_equal(a[key], b[key])
        c = simulate(sample_scenario("SM", 124, length=192))
        self.assertFalse(np.array_equal(a["G"], c["G"]))

    def test_shapes_and_labels(self):
        for cls in ("NORMAL", "ECL", "FLOOD"):
            r = simulate(sample_scenario(cls, 7, length=192))
            self.assertEqual(r["G"].shape, (192, len(cf.GLOBAL_FEATURES)))
            self.assertEqual(r["X"].shape, (192, cf.M_MAX, len(cf.NODE_FEATURES)))
            self.assertTrue(np.isfinite(r["G"]).all() and np.isfinite(r["X"]).all())
            labels = set(np.unique(r["y"]).tolist())
            if cls == "NORMAL":
                self.assertEqual(labels, {0})
            else:                                   # -1 marks the grace period after the attack (ignored)
                self.assertIn(cf.CLASS_ID[cls], labels)
                self.assertTrue(labels <= {-1, 0, cf.CLASS_ID[cls]}, labels)
                self.assertEqual(int(r["y"][0]), 0, "every simulation starts in normal operation")
        self.assertTrue(simulate(sample_scenario("ECL", 7, length=192))["node_y"].any())

    def test_short_simulations_are_rejected(self):
        with self.assertRaises(ValueError):
            sample_scenario("DS", 1, length=96)


class PipelineTest(unittest.TestCase):
    """Dataset, classical baselines, statistics and retrieval on a tiny corpus."""

    @classmethod
    def setUpClass(cls):
        cls.splits, cls.scaler = dt.build_dataset(TINY, workers=1, force=True, log=lambda m: None)

    @classmethod
    def tearDownClass(cls):
        for d in cf.CACHE_DIR.glob("unittest_*"):
            shutil.rmtree(d, ignore_errors=True)

    def test_splits_do_not_share_simulations(self):
        seeds = {n: {m["seed"] for m in s.meta} for n, s in self.splits.items() if not n.startswith("cov")}
        names = list(seeds)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(seeds[a] & seeds[b], f"{a} and {b} share simulations")

    def test_classical_baseline_beats_chance(self):
        g_idx, _ = cf.feature_indices("early")
        est, deterministic = ml.build_classical("HGB", 0, TINY)
        self.assertTrue(deterministic)
        tr, te = self.splits["train"], self.splits["test"]
        est.fit(dt.endpoint_matrix(tr, g_idx), tr.ep_y)
        prob = ml.predict_proba_full(est, dt.endpoint_matrix(te, g_idx))
        self.assertEqual(prob.shape, (len(te.ep_y), len(cf.CLASSES)))
        np.testing.assert_allclose(prob.sum(axis=1), 1.0, atol=1e-6)
        metrics = eg.compute_metrics(te.ep_y, prob)
        self.assertGreater(float(metrics["macro_f1"]), float(2.0 / len(cf.CLASSES)))
        self.assertIn("det_rate", eg.scenario_metrics(te, prob.argmax(axis=1)))

    def test_retrieval_memory(self):
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(4, 16))
        y = rng.integers(0, 4, size=400)
        emb = centres[y] + 0.1 * rng.normal(size=(400, 16))
        mem = rag.Memory.build(emb[:300], y[:300], cap=200, seed=0)
        sims, idx = mem.topk(emb[300:], 8)
        votes = rag.knn_probs(mem, sims, idx, 8, 0.1)
        self.assertGreater((votes.argmax(axis=1) == y[300:]).mean(), 0.95)
        far = mem.topk(rng.normal(size=(50, 16)) * 5.0, 8)[0]
        self.assertGreater(rag.novelty_score(far).mean(), rag.novelty_score(sims).mean())

    def test_exposure_and_calibrated_alarms(self):
        te, va = self.splits["test"], self.splits["val"]
        self.assertEqual(te.exposure.shape, te.y.shape)
        self.assertFalse(te.exposure[te.y == 0].any(), "no adversarial action outside the attack")
        self.assertTrue(te.ep_exposed[te.ep_y == 0].all())
        always = np.isin(te.ep_y, [cf.CLASS_ID[c] for c in ("TW", "ECL", "PART", "DELAY", "FLOOD")])
        self.assertTrue(te.ep_exposed[always].all(), "continuous attacks act in every window")
        rng = np.random.default_rng(0)
        prob = rng.dirichlet(np.ones(len(cf.CLASSES)), size=len(va.ep_y))
        thr = eg.alarm_threshold(prob, va.ep_y, 0.05)
        self.assertLessEqual((eg.attack_score(prob)[va.ep_y == 0] >= thr).mean(), 0.05 + 1e-9)
        prob_te = rng.dirichlet(np.ones(len(cf.CLASSES)), size=len(te.ep_y))
        cal = eg.calibrated_metrics(te, prob_te, thr)
        self.assertTrue(0.0 <= cal["cal_fpr"] <= 1.0 and 0.0 <= cal["cal_det_rate"] <= 1.0)
        seen = eg.exposure_metrics(te, prob_te.argmax(axis=1))
        self.assertTrue(0.0 < seen["exposed_share"] <= 1.0)

    def test_normal_only_split_and_outcomes(self):
        quiet, te = self.splits["test_normal"], self.splits["test"]
        self.assertEqual(quiet.n_sims, TINY.n_normal)
        self.assertTrue((quiet.sim_cls == 0).all() and (quiet.ep_y == 0).all())
        rng = np.random.default_rng(1)
        prob = rng.dirichlet(np.ones(len(cf.CLASSES)), size=len(te.ep_y))
        hot = eg.attack_score(prob) >= 0.8
        out = eg.scenario_outcomes(te, hot)
        sc = eg.scenario_metrics(te, prob.argmax(axis=1), hot=hot)
        attack = te.sim_cls != 0
        self.assertAlmostEqual(float(np.nanmean(out[attack, 0])), sc["det_rate"], places=9)
        self.assertAlmostEqual(float(np.nanmean(out[~attack, 2])), sc["far_scenario"], places=9)
        self.assertEqual(float(np.nanmedian(out[attack, 1])) if np.isfinite(out[attack, 1]).any() else -1.0,
                         sc["delay_median"] if np.isfinite(sc["delay_median"]) else -1.0)
        self.assertTrue(np.isnan(out[attack, 2]).all() and np.isnan(out[~attack, :2]).all())

    def test_merged_selfish_mining(self):
        y = np.array([cf.CLASS_ID[c] for c in ("SM", "STUB", "SM", "STUB", "NORMAL")])
        swapped = np.array([cf.CLASS_ID[c] for c in ("STUB", "SM", "STUB", "SM", "NORMAL")])
        prob = np.eye(len(cf.CLASSES))[swapped]
        m = eg.compute_metrics(y, prob)
        self.assertEqual(m["f1_SM"], 0.0)
        self.assertEqual(m["f1_SM_STUB"], 1.0)
        self.assertEqual(m["merged_macro_f1"], 1.0)

    def test_dual_memory_helpers(self):
        ref = np.array([0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(rag.novelty_percentile(np.array([0.05, 0.25, 0.9]), ref), [0.0, 0.5, 1.0])
        y = np.array([0, 1, 1, 0])
        prob = np.array([[0.9, 0.1], [0.6, 0.4], [0.6, 0.4], [0.8, 0.2]])
        votes = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
        lam = rag.tune_mixture(prob, votes, y)
        self.assertEqual(((1 - lam) * prob + lam * votes).argmax(axis=1).tolist(), y.tolist())

    def test_hybrid_memory_key(self):
        rng = np.random.default_rng(0)
        emb, stats = rng.normal(size=(20, 8)), rng.normal(size=(20, 30)) * 50.0
        key = rag.hybrid_key(emb, stats)
        self.assertEqual(key.shape, (20, 38))
        np.testing.assert_allclose(np.linalg.norm(key[:, :8], axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(key[:, 8:], axis=1), 1.0, atol=1e-5)

    def test_statistics(self):
        self.assertEqual(eg.cliffs_delta(np.array([3.0, 4.0, 5.0]), np.array([0.0, 1.0, 2.0])), 1.0)
        adj = eg.holm(np.array([0.01, 0.04, 0.03]))
        self.assertTrue((adj >= np.array([0.01, 0.04, 0.03])).all() and (adj <= 1.0).all())


class KnowledgeBaseTest(unittest.TestCase):
    def test_cards_and_ranking(self):
        kb = rag.KnowledgeBase()
        ranked = kb.rank({"lowfee_spam": 6.0, "backlog": 5.0, "slow_confirmation": 4.0})
        self.assertEqual(len(ranked), len(cf.CLASSES) - 1)
        self.assertEqual(ranked[0][0], "FLOOD")
        self.assertEqual(kb.rank({"frozen_clock": 6.0, "timestamp_disorder": 5.0, "difficulty_drop": 4.0})[0][0], "TW")

    def test_report_only_uses_retrieved_evidence(self):
        kb = rag.KnowledgeBase()
        tags = {"split_views": 5.0, "views_diverge": 4.0}
        ranked = kb.rank(tags)
        ctx = rag.build_context(kb, tags, ranked, pred=ranked[0][0], prob=0.9, novelty=0.1, neighbors=[])
        text = rag.render_report(ctx)
        self.assertIn(ranked[0][0], text)
        self.assertGreaterEqual(rag.groundedness(text, ctx), 0.99)


class RealDataTest(unittest.TestCase):
    def test_header_features_react_to_a_dominant_miner(self):
        rng = np.random.default_rng(1)
        n = 600
        ts = np.cumsum(rng.exponential(13.0, size=n))
        miner = rng.choice([f"pool{i}" for i in range(8)], size=n).astype(object)
        miner[400:520] = "newcomer"                       # 120 consecutive blocks by an unknown miner
        f = realdata.chain_features(ts, miner, np.full(n, 1e15), 13.0)
        self.assertEqual(list(f.columns[:len(realdata.FEATURES)]), realdata.FEATURES)
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        self.assertGreater(f["miner_top"][450:520].mean(), 0.95)
        self.assertLess(f["miner_top"][200:380].mean(), 0.5)

    def test_csv_loader_accepts_common_column_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "etc_sample.csv"
            p.write_text("number;time;guessed_miner;difficulty\n"
                         "100;2020-08-01 00:00:00;a;10\n101;2020-08-01 00:00:13;b;10\n102;2020-08-01 00:00:27;a;11\n",
                         encoding="utf-8")
            df = realdata.load_headers(p)
            self.assertEqual(df["height"].tolist(), [100, 101, 102])
            self.assertEqual(np.diff(df["timestamp"]).tolist(), [13.0, 14.0])
            self.assertEqual(realdata.sidecar(p, df)["target_interval"], 13.0)


class PublicDatasetTest(unittest.TestCase):
    """Importers of the public research datasets, on small files that follow their documented layout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self._calib = realdata.CALIB_DIR
        realdata.CALIB_DIR = self.root / "calibration"

    def tearDown(self):
        realdata.CALIB_DIR = self._calib
        self.tmp.cleanup()

    def test_block_arrival_times(self):
        d = self.root / "block-arrival-times" / "data"
        d.mkdir(parents=True)
        a, b = "a" * 64, "b" * 64  # height, hash, arrival in ms; no header
        (d / "alice.csv").write_text(f"100,{a},1700000000000\n101,{b},1700000600500\n", encoding="utf-8")
        (d / "bob.csv").write_text(f"100,{a},1700000001200\n101,{b},1700000600100\n", encoding="utf-8")
        out = realdata.import_arrival_times(d.parent, out_dir=self.root)
        per = realdata.read_frame(realdata.CALIB_DIR / "btc_block_arrivals.csv")
        self.assertEqual(per["n_sources"].tolist(), [2, 2])
        self.assertAlmostEqual(float(per["spread"].iloc[0]), 1.2, places=3)
        self.assertAlmostEqual(float(per["first_seen"].iloc[1]), 1700000600.1, places=3)
        df = realdata.load_headers(out)
        info = realdata.sidecar(out, df)
        self.assertFalse(info["use_miner"])
        self.assertEqual(info["timestamps"], "arrival")

    def test_stale_blocks_and_raw_header(self):
        header = ((2).to_bytes(4, "little") + bytes(64) + (1700000123).to_bytes(4, "little")
                  + (0x17034219).to_bytes(4, "little") + bytes(4)).hex()
        self.assertEqual(realdata.parse_btc_header(header)["time"], 1700000123)
        f = self.root / "stale-blocks.csv"
        f.write_text(f"800050,{'c' * 64},{header}\n800120,{'d' * 64},\n", encoding="utf-8")
        st = realdata.read_frame(realdata.import_stale_blocks(f))
        self.assertEqual(st["height"].tolist(), [800050, 800120])
        self.assertEqual(st["time"][0], 1700000123)
        hdr = pd.DataFrame({"height": [800049, 800050, 800051], "timestamp": [0.0, 600.0, 1200.0], "miner": "x",
                            "difficulty": np.nan, "first_seen": np.nan, "stale": np.nan, "suspect": np.nan, "hash": ""})
        self.assertEqual(realdata.attach_calibration(hdr, "btc")["stale"].iloc[1], 1.0)

    def test_qubic_blocks(self):
        d = self.root / "qubic" / "data"
        d.mkdir(parents=True)
        rows = [{"block_height": 10 + i, "block_hash": f"{i:064x}", "timestamp": 1756000000 + 120 * i,
                 "is_orphan": False, "is_qubic": i % 3 == 0} for i in range(30)]
        rows += [{"block_height": 15, "block_hash": "f" * 64, "timestamp": 1756000601, "is_orphan": True,
                  "is_qubic": False}]
        pd.DataFrame(rows).to_csv(d / "all_blocks.csv", index=False)
        pd.DataFrame([{"start_height": 12, "end_height": 20}]).to_csv(d / "selfish_mining_blocks.csv", index=False)
        out = realdata.import_qubic(d.parent, out_dir=self.root)
        df = realdata.load_headers(out)
        self.assertEqual(len(df), 30)
        self.assertEqual(int(df["stale"].sum()), 1)
        self.assertEqual(int(df.loc[df["height"] == 15, "stale"].iloc[0]), 1)
        self.assertEqual(int(df["suspect"].sum()), 10)
        info = realdata.sidecar(out, df)
        self.assertEqual((info["chain"], info["target_interval"], info["use_miner"]), ("xmr", 120.0, False))
        self.assertEqual(info["incidents"][0]["start_height"], 12)

    def test_fork_pair(self):
        main = pd.DataFrame({"number": range(100, 120), "hash": [f"{i:064x}" for i in range(20)],
                             "timestamp": [1596000000 + 13 * i for i in range(20)], "miner": "0xattacker"})
        lost = main.iloc[:15].copy()
        lost.loc[lost.index[10:], "hash"] = [f"{900 + i:064x}" for i in range(5)]
        main.to_csv(self.root / "etc_jul2020_main.csv", index=False)
        lost.to_csv(self.root / "etc_jul2020_stale.csv", index=False)
        out = realdata.import_fork_pair(self.root / "etc_jul2020_main.csv", self.root / "etc_jul2020_stale.csv",
                                        out_dir=self.root)
        df = realdata.load_headers(out)
        self.assertEqual(df.loc[df["stale"] > 0, "height"].tolist(), [110, 111, 112, 113, 114])
        inc = realdata.sidecar(out, df)["incidents"][0]
        self.assertEqual((inc["start_height"], inc["end_height"]), (110, 114))

    def test_feature_sets_follow_what_a_file_contains(self):
        self.assertEqual(realdata.feature_set(), realdata.FEATURES)
        no_id = realdata.feature_set(diff=False, stale=True, miner=False)
        self.assertFalse(set(no_id) & set(realdata.MINER_FEATURES + realdata.DIFF_FEATURES))
        self.assertTrue(set(realdata.STALE_FEATURES) <= set(no_id))
        n = 200
        stale = np.zeros(n)
        stale[150:170] = 1
        f = realdata.chain_features(600.0 * np.arange(n), np.arange(n) % 7, np.ones(n), 600.0, stale=stale)
        self.assertEqual(f["stale_rate"][100], 0.0)
        self.assertGreater(f["stale_rate"][169], 0.8)
        self.assertGreater(f["stale_burst"][169], 0.8)

    def test_every_dataset_of_the_reproducibility_list_has_an_importer(self):
        for d in reproduce.DATASETS:
            (self.root / "sources" / d["name"]).mkdir(parents=True)
        seen = [r["dataset"].split("/")[0] for r in realdata.import_sources(self.root / "sources", log=lambda m: None)]
        self.assertEqual(sorted(set(seen) | {"forks"}), sorted(d["name"] for d in reproduce.DATASETS))


class ReproducibilityTest(unittest.TestCase):
    def test_hash_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.py", Path(tmp) / "b.py"
            a.write_bytes(b"x = 1\ny = 2\n")
            b.write_bytes(b"x = 1\r\ny = 2\r\n")
            self.assertEqual(reproduce.sha256_file(a), reproduce.sha256_file(b))

    def test_every_source_file_is_tracked(self):
        on_disk = {p.name for p in ROOT.glob("*.py")} - {"reproduce.py"}
        self.assertTrue(on_disk <= set(reproduce.SOURCES), on_disk - set(reproduce.SOURCES))


@unittest.skipUnless(ml.HAS_TORCH, "PyTorch is not installed")
class NeuralTest(unittest.TestCase):
    def test_forward_and_backward(self):
        import torch

        g_idx, v_idx = cf.feature_indices("early")
        b, w, m = 4, TINY.window, cf.M_MAX
        g = torch.randn(b, w, len(g_idx))
        x = torch.randn(b, w, m, len(v_idx))
        adj = (torch.rand(b, m, m) > 0.7).float()
        mask = torch.ones(b, m, dtype=torch.bool)
        for name in cf.NEURAL_BASELINES + [cf.PROPOSED]:
            model = ml.build_neural(name, len(g_idx), len(v_idx), TINY, g_idx=g_idx)
            out = ml.forward(model, g, x, adj, mask)     # global models only receive ``g``
            logits = out["logits"]
            self.assertEqual(tuple(logits.shape), (b, len(cf.CLASSES)), name)
            logits.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), name)
        full = ml.build_neural(cf.PROPOSED, len(g_idx), len(v_idx), TINY, g_idx=g_idx)
        self.assertEqual(tuple(ml.forward(full, g, x, adj, mask)["node_logits"].shape), (b, m))
        n_g, n_v = len(g_idx), len(v_idx)
        ablations = {                                                         # the ablations of the article
            "use_graph": ml.build_neural(cf.PROPOSED, n_g, n_v, TINY, g_idx=g_idx, use_graph=False),
            "use_adj": ml.build_neural(cf.PROPOSED, n_g, n_v, TINY, g_idx=g_idx, use_adj=False),
            "use_gate": ml.build_neural(cf.PROPOSED, n_g, n_v, TINY, g_idx=g_idx, use_gate=False),
            "node_head": ml.build_neural(cf.PROPOSED, n_g, n_v, TINY, g_idx=g_idx, node_head=False),
        }
        for flag, ablated in ablations.items():
            out = ml.forward(ablated, g, x, adj, mask)
            self.assertEqual(tuple(out["logits"].shape), (b, len(cf.CLASSES)), flag)
            self.assertEqual("node_logits" in out, flag not in ("use_graph", "node_head"), flag)


if __name__ == "__main__":
    unittest.main(verbosity=2)
