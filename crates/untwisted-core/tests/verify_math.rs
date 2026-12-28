use untwisted_core::alexander::{AlexPair, LazyAlexScreener, direct_fingerprint};
use untwisted_core::diagram::{Diagram, MAX_DARTS, Rng};
use untwisted_core::goeritz::GoeritzTable;

fn pd_10_8() -> Vec<[i32; 4]> {
    vec![
        [8, 19, 9, 0], [0, 9, 1, 10], [10, 1, 11, 2], [2, 11, 3, 12], [12, 3, 13, 4],
        [4, 18, 5, 17], [16, 6, 17, 5], [6, 16, 7, 15], [14, 8, 15, 7], [18, 13, 19, 14],
    ]
}

fn pd_trefoil() -> Vec<[i32; 4]> {
    vec![[1, 5, 2, 4], [3, 1, 4, 6], [5, 3, 6, 2]]
}

#[test]
fn moves_preserve_knot_invariants() {
    let start = Diagram::from_pd(&pd_10_8()).unwrap();
    let base_gt = GoeritzTable::build(&start).unwrap();
    let base_det = base_gt.base_det();
    let base_fp = direct_fingerprint(&start).unwrap();
    assert_eq!(base_det, 29, "det(10_8) must be 29");

    let mut diag = start;
    let mut rng = Rng::from_seed(42);
    let mut r3_buf = [0u8; MAX_DARTS];
    let mut r2_buf = [0u8; MAX_DARTS];
    let mut flype_buf = [(0u8, 0u8, 0u64); 64];

    let mut counts = [0usize; 6]; // r1+, r1-, r2+, r2-, r3, flype
    for step in 0..300 {
        let r = rng.gen_range(100);
        let n = diag.num_crossings();
        if r < 10 && n < 24 {
            let d = rng.gen_range(4 * n) as u8;
            if diag.apply_r1_add(d, (rng.next_u64() & 1) != 0, (rng.next_u64() & 1) != 0) {
                counts[0] += 1;
            }
        } else if r < 25 {
            if let Some(d) = diag.find_r1_remove() {
                assert!(diag.apply_r1_remove(d));
                counts[1] += 1;
            }
        } else if r < 50 && n < 22 {
            if let Some((d1, d2, ov)) = diag.random_r2_add(&mut rng) {
                assert!(diag.apply_r2_add(d1, d2, ov));
                counts[2] += 1;
            }
        } else if r < 70 {
            let nr2 = diag.find_r2_removes(&mut r2_buf);
            if nr2 > 0 {
                let d0 = r2_buf[rng.gen_range(nr2)];
                assert!(diag.apply_r2_remove(d0));
                counts[3] += 1;
            }
        } else if r < 88 {
            let nr3 = diag.find_r3_moves(&mut r3_buf);
            if nr3 > 0 {
                let d0 = r3_buf[rng.gen_range(nr3)];
                assert!(diag.apply_r3(d0));
                counts[4] += 1;
            }
        } else {
            let nf = diag.find_flypes(&mut flype_buf);
            if nf > 0 {
                let (c, s, mask) = flype_buf[rng.gen_range(nf)];
                assert!(diag.apply_flype(c, s, mask));
                counts[5] += 1;
            }
        }
        assert!(diag.is_valid_knot(), "Invalid knot at step {step}");
        let gt = GoeritzTable::build(&diag).unwrap();
        assert_eq!(gt.base_det(), base_det, "det changed at step {step}");
        let fp = direct_fingerprint(&diag).unwrap();
        assert_eq!(fp, base_fp, "Alexander fingerprint changed at step {step}");
    }
    assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0 && counts[3] > 0 && counts[4] > 0,
        "Expected all move types exercised: {counts:?}");
}

#[test]
fn pass_moves_preserve_knot_invariants() {
    let start = Diagram::from_pd(&pd_10_8()).unwrap();
    let base_det = GoeritzTable::build(&start).unwrap().base_det();
    let base_fp = direct_fingerprint(&start).unwrap();
    let mut diag = start;
    let mut rng = Rng::from_seed(98765);
    // First grow to 16 crossings so bridges of length >= 2 abound
    for _ in 0..3 {
        if let Some((d1, d2, ov)) = diag.random_r2_add(&mut rng) {
            diag.apply_r2_add(d1, d2, ov);
        }
    }
    let mut pass_ok = 0usize;
    let mut pass_shrink = 0usize;
    for step in 0..120 {
        let only_shrink = (step % 3) == 0;
        if let Some((d_start, len, path)) = diag.find_pass_move(&mut rng, only_shrink, 3, 24) {
            let before = diag.num_crossings();
            assert!(diag.apply_pass(d_start, len, &path), "apply_pass failed at step {step}");
            assert!(diag.is_valid_knot(), "Invalid knot after pass at step {step}");
            let gt = GoeritzTable::build(&diag).unwrap();
            assert_eq!(gt.base_det(), base_det, "det changed after pass at step {step}");
            assert_eq!(direct_fingerprint(&diag).unwrap(), base_fp, "Alex changed after pass at step {step}");
            pass_ok += 1;
            if diag.num_crossings() < before {
                pass_shrink += 1;
            }
        } else if diag.num_crossings() < 20 {
            if let Some((d1, d2, ov)) = diag.random_r2_add(&mut rng) {
                diag.apply_r2_add(d1, d2, ov);
            }
        }
    }
    assert!(pass_ok >= 20, "Expected >=20 valid pass moves, got {pass_ok}");
    eprintln!("PASS MOVE VERIFIED: {pass_ok} moves ({pass_shrink} shrinking), 100% invariant-preserving!");
}

#[test]
fn goeritz_and_alexander_updates_match_direct_recomputation() {
    // Expand 10_8 to 14 crossings so we test a non-minimal diagram too!
    let mut diag = Diagram::from_pd(&pd_10_8()).unwrap();
    let mut rng = Rng::from_seed(12345);
    for _ in 0..2 {
        let (d1, d2, ov) = diag.random_r2_add(&mut rng).unwrap();
        assert!(diag.apply_r2_add(d1, d2, ov));
    }
    let m = diag.num_crossings();
    assert_eq!(m, 14);

    let gt = GoeritzTable::build(&diag).unwrap();
    let mut alex = LazyAlexScreener::new(&diag);

    // 1. Verify ALL single flips (rank-1)
    for a in 0..m {
        let mut flipped = diag;
        flipped.flip_crossing(a);
        let dir_det = GoeritzTable::build(&flipped).map_or(0, |g| g.base_det());
        assert_eq!(gt.det_after_1(a), dir_det, "Goeritz rank-1 mismatch at {a}");
        let pred_fp = alex.fingerprint_after(&[a]).unwrap();
        if let Some(dir_fp) = direct_fingerprint(&flipped) {
            assert_eq!(pred_fp, dir_fp, "Alexander rank-1 mismatch at {a}");
        }
    }

    // 2. Verify 30 pairs (rank-2)
    for a in 0..6 {
        for b in (a + 1)..11 {
            let mut flipped = diag;
            flipped.flip_crossing(a);
            flipped.flip_crossing(b);
            let dir_det = GoeritzTable::build(&flipped).map_or(0, |g| g.base_det());
            assert_eq!(gt.det_after_2(a, b), dir_det, "Goeritz rank-2 mismatch at ({a},{b})");
            let pred_fp = alex.fingerprint_after(&[a, b]).unwrap();
            if let Some(dir_fp) = direct_fingerprint(&flipped) {
                assert_eq!(pred_fp, dir_fp, "Alexander rank-2 mismatch at ({a},{b})");
            }
        }
    }

    // 3. Verify 20 triples (rank-3) and 5-subsets (rank-5)
    for a in 0..3 {
        for b in (a + 1)..5 {
            for c in (b + 1)..8 {
                let mut flipped = diag;
                flipped.flip_crossing(a);
                flipped.flip_crossing(b);
                flipped.flip_crossing(c);
                let dir_det = GoeritzTable::build(&flipped).map_or(0, |g| g.base_det());
                assert_eq!(gt.det_after_3(a, b, c), dir_det, "Goeritz rank-3 mismatch");
                assert_eq!(gt.det_after_k(&[a, b, c]), dir_det, "Goeritz general k=3 mismatch");
                let pred_fp = alex.fingerprint_after(&[a, b, c]).unwrap();
                if let Some(dir_fp) = direct_fingerprint(&flipped) {
                    assert_eq!(pred_fp, dir_fp, "Alexander rank-3 mismatch");
                }
            }
        }
    }

    // 4. Verify AVX-512 vs scalar bit-for-bit equality for k=2 and k=3!
    let mut s2 = Vec::new();
    let mut v2 = Vec::new();
    gt.screen_k2_unknot_scalar(&mut s2);
    gt.screen_k2_unknot(&mut v2);
    assert_eq!(s2, v2, "k=2 AVX-512 vs scalar mismatch");

    let mut s3 = Vec::new();
    let mut v3 = Vec::new();
    gt.screen_k3_unknot_scalar(&mut s3);
    gt.screen_k3_unknot(&mut v3);
    assert_eq!(s3, v3, "k=3 AVX-512 vs scalar mismatch");

    // 5. Verify k=5 Schur complement matches det_after_k on trefoil expanded to 9 crossings!
    let mut tr = Diagram::from_pd(&pd_trefoil()).unwrap();
    for _ in 0..3 {
        let (d1, d2, ov) = tr.random_r2_add(&mut rng).unwrap();
        tr.apply_r2_add(d1, d2, ov);
    }
    let gtr = GoeritzTable::build(&tr).unwrap();
    let mut schur_hits = Vec::new();
    gtr.screen_k5_unknot_cpu(&mut schur_hits, 10000);
    let mut direct_hits = Vec::new();
    let mt = tr.num_crossings();
    for a in 0..mt {
        for b in (a + 1)..mt {
            for c in (b + 1)..mt {
                for d in (c + 1)..mt {
                    for e in (d + 1)..mt {
                        if gtr.det_after_k(&[a, b, c, d, e]) == 1 {
                            direct_hits.push([a as u8, b as u8, c as u8, d as u8, e as u8]);
                        }
                    }
                }
            }
        }
    }
    schur_hits.sort_unstable();
    direct_hits.sort_unstable();
    assert_eq!(schur_hits, direct_hits, "k=5 Schur vs direct mismatch!");
    let _ = AlexPair::build(&tr, 2);
}

#[test]
fn v3_gordon_litherland_and_sign_pruned_avx512_match_scalar() {
    use untwisted_core::goeritz::{SignConstraint, gordon_litherland_signature};

    let tr = Diagram::from_pd(&pd_trefoil()).unwrap();
    assert_eq!(gordon_litherland_signature(&tr), -2, "positive trefoil sigma must be -2");
    assert_eq!(gordon_litherland_signature(&tr.mirrored()), 2, "mirror trefoil sigma must be +2");

    let start = Diagram::from_pd(&pd_10_8()).unwrap();
    let base_sig = gordon_litherland_signature(&start);
    let mut diag = start;
    let mut rng = Rng::from_seed(2026);
    let mut r3_buf = [0u8; MAX_DARTS];
    for step in 0..80 {
        let r = rng.gen_range(100);
        if r < 30 {
            if let Some((ds, l, p)) = diag.find_pass_move(&mut rng, false, 3, 24) {
                diag.apply_pass(ds, l, &p);
            }
        } else if r < 70 && diag.num_crossings() < 24 {
            if let Some((d1, d2, ov)) = diag.random_r2_add_smart(&mut rng) {
                diag.apply_r2_add(d1, d2, ov);
            }
        } else {
            let nr3 = diag.find_r3_moves(&mut r3_buf);
            if nr3 > 0 {
                diag.apply_r3(r3_buf[rng.gen_range(nr3)]);
            }
        }
        assert_eq!(
            gordon_litherland_signature(&diag),
            base_sig,
            "Gordon-Litherland signature changed at step {step}!"
        );
    }

    let mut gt = GoeritzTable::new_boxed();
    assert!(gt.rebuild_v3(&diag, 3, 12));
    for mask in 0u8..=7u8 {
        let sc = SignConstraint { allowed_p_mask: mask };
        let mut hs = Vec::new();
        let mut hv = Vec::new();
        let ts = gt.screen_k2_v3_scalar(sc, &mut hs);
        let tv = gt.screen_k2_v3(sc, &mut hv);
        assert_eq!(ts, tv);
        assert_eq!(hs, hv, "k=2 v3 AVX-512 vs scalar mismatch for mask {mask}");
    }
    for mask in 0u8..=15u8 {
        let sc = SignConstraint { allowed_p_mask: mask };
        let mut hs = Vec::new();
        let mut hv = Vec::new();
        let ts = gt.screen_k3_v3_scalar(sc, &mut hs);
        let tv = gt.screen_k3_v3(sc, &mut hv);
        assert_eq!(ts, tv);
        assert_eq!(hs, hv, "k=3 v3 AVX-512 vs scalar mismatch for mask {mask}");
    }
}

#[test]
fn v3_virtual_r2_and_sherman_morrison_exact_match() {
    let mut diag = Diagram::from_pd(&pd_10_8()).unwrap();
    let mut rng = Rng::from_seed(7777);
    let mut gt = GoeritzTable::new_boxed();
    let mut extra_mvs = Vec::new();
    let mut real_cs = Vec::new();
    let mut checked_virt = 0usize;

    for _ep in 0..25 {
        if diag.num_crossings() < 18 {
            if let Some((d1, d2, ov)) = diag.random_r2_add_smart(&mut rng) {
                diag.apply_r2_add(d1, d2, ov);
            }
        } else if let Some((ds, l, p)) = diag.find_pass_move(&mut rng, false, 2, 22) {
            diag.apply_pass(ds, l, &p);
        }
        assert!(gt.rebuild_v3(&diag, 64, 16));

        // 1. Verify EVERY virtual R2+ column matches materialized R2+ + flip_crossing on det & writhe!
        for col in 0..gt.m {
            let tag = gt.orig_idx[col];
            if tag < 128 {
                continue;
            }
            extra_mvs.clear();
            let mat = gt
                .materialize_columns(&diag, &[col as u8], &mut extra_mvs, &mut real_cs)
                .expect("Virtual R2+ must materialize cleanly!");
            let c_new = real_cs[0];
            let (mat_writhes, _) = mat.crossing_writhes_and_in_darts();
            let expected_w = if col < gt.n_pos { 1i8 } else { -1i8 };
            assert_eq!(
                mat_writhes[c_new], expected_w,
                "Virtual R2+ writhe prediction mismatch!"
            );

            let mut mat_flipped = mat;
            mat_flipped.flip_crossing(c_new);
            let dir_det = GoeritzTable::build(&mat_flipped).map_or(0, |g| g.base_det());
            assert_eq!(
                gt.det_after_1(col),
                dir_det,
                "Virtual R2+ single-flip determinant mismatch!"
            );

            // Also test pair `(real_col_0, virt_col)`!
            if gt.orig_idx[0] < 64 {
                extra_mvs.clear();
                let mat2 = gt
                    .materialize_columns(&diag, &[0u8, col as u8], &mut extra_mvs, &mut real_cs)
                    .unwrap();
                let mut mf2 = mat2;
                for &rc in &real_cs {
                    mf2.flip_crossing(rc);
                }
                let dir_det2 = GoeritzTable::build(&mf2).map_or(0, |g| g.base_det());
                assert_eq!(
                    gt.det_after_2(0, col),
                    dir_det2,
                    "Virtual R2+ pair determinant mismatch!"
                );
            }
            checked_virt += 1;
        }

        // 2. Verify Sherman-Morrison `flip_col_in_place` across 2 consecutive real flips!
        let mut gt_sm = GoeritzTable::build(&diag).unwrap();
        let mut df = diag;
        if gt_sm.flip_col_in_place(0) {
            df.flip_crossing(0);
            let gt_dir = GoeritzTable::build(&df).unwrap();
            assert_eq!(gt_sm.base_det(), gt_dir.base_det(), "SM flip 1 base_det mismatch");
            for i in 0..df.num_crossings() {
                assert_eq!(gt_sm.det_after_1(i), gt_dir.det_after_1(i), "SM flip 1 det_after_1 mismatch");
            }
        }
    }
    assert!(checked_virt >= 50, "Expected >=50 virtual R2+ checks, got {checked_virt}");
}

#[test]
fn v3_protected_pass_commutes_with_flips() {
    let mut diag = Diagram::from_pd(&pd_10_8()).unwrap();
    let mut rng = Rng::from_seed(314159);
    for _ in 0..4 {
        if let Some((d1, d2, ov)) = diag.random_r2_add_smart(&mut rng) {
            diag.apply_r2_add(d1, d2, ov);
        }
    }
    let mut prot_mask = (1u64 << 1) | (1u64 << 4);
    let mut tested = 0usize;
    for _ in 0..60 {
        if let Some((ds, l, path)) = diag.find_pass_move_avoiding(&mut rng, prot_mask, false, 2, 24) {
            // Flip BEFORE pass:
            let mut before_flipped = diag;
            for c in 0..before_flipped.num_crossings() {
                if (prot_mask & (1u64 << c)) != 0 {
                    before_flipped.flip_crossing(c);
                }
            }
            let det_before = GoeritzTable::build(&before_flipped).map_or(0, |g| g.base_det());
            let fp_before = direct_fingerprint(&before_flipped);

            // Apply pass, remap mask, THEN flip:
            let new_mask = diag.apply_pass_remap_mask(ds, l, &path, prot_mask).unwrap();
            assert_eq!(new_mask.count_ones(), 2);
            prot_mask = new_mask;

            let mut after_flipped = diag;
            for c in 0..after_flipped.num_crossings() {
                if (prot_mask & (1u64 << c)) != 0 {
                    after_flipped.flip_crossing(c);
                }
            }
            let det_after = GoeritzTable::build(&after_flipped).map_or(0, |g| g.base_det());
            let fp_after = direct_fingerprint(&after_flipped);
            assert_eq!(det_before, det_after, "Protected pass broke flipped determinant!");
            if let (Some(fb), Some(fa)) = (fp_before, fp_after) {
                assert_eq!(fb, fa, "Protected pass broke flipped Alexander fingerprint!");
            }
            tested += 1;
        } else if diag.num_crossings() < 22 {
            if let Some((d1, d2, ov)) = diag.random_r2_add_smart(&mut rng) {
                diag.apply_r2_add(d1, d2, ov);
            }
        }
    }
    assert!(tested >= 15, "Expected >=15 protected pass moves tested, got {tested}");
}

#[test]
fn v6_o1_gordon_litherland_single_flip_profile_exact() {
    use untwisted_core::goeritz::{gordon_litherland_signature, single_flip_profile_with_sig};

    let mut diag = Diagram::from_pd(&pd_10_8()).unwrap();
    let base_sig = gordon_litherland_signature(&diag);
    let mut rng = Rng::from_seed(0x6666_2026);
    let mut r3_buf = [0u8; MAX_DARTS];
    let mut total_checked = 0usize;
    let mut nonzero_jumps = 0usize;

    for step in 0..80 {
        let n = diag.num_crossings();
        if let Some(prof) = single_flip_profile_with_sig(&diag, base_sig) {
            assert_eq!(prof.m, n);
            let gt = GoeritzTable::build(&diag).unwrap();
            assert_eq!(prof.base_det, gt.base_det(), "base_det mismatch at step {step}");
            for c in 0..n {
                let mut fl = diag;
                fl.flip_crossing(c);
                let exact_sig = gordon_litherland_signature(&fl);
                let exact_det = GoeritzTable::build(&fl).map_or(0, |g| g.base_det());
                assert_eq!(
                    prof.sig_after[c], exact_sig,
                    "O(1) GL sig_after mismatch at step {step}, c={c} (n={n})"
                );
                assert_eq!(
                    prof.det_after[c], exact_det,
                    "O(1) GL det_after mismatch at step {step}, c={c} (n={n})"
                );
                if exact_sig != base_sig {
                    nonzero_jumps += 1;
                }
                total_checked += 1;
            }
        }
        // Mutate diagram up to 24 crossings using R2+, Pass, R3, R2-
        let r = rng.gen_range(100);
        if n < 22 && r < 40 {
            if let Some((d1, d2, ov)) = diag.random_r2_add_smart(&mut rng) {
                diag.apply_r2_add(d1, d2, ov);
            }
        } else if r < 70 {
            let nr3 = diag.find_r3_moves(&mut r3_buf);
            if nr3 > 0 {
                diag.apply_r3(r3_buf[rng.gen_range(nr3)]);
            }
        } else if let Some((ds, l, p)) = diag.find_pass_move(&mut rng, false, 3, 24) {
            diag.apply_pass(ds, l, &p);
        }
    }
    assert!(total_checked >= 1000, "Expected >= 1000 crossings checked, got {total_checked}");
    assert!(nonzero_jumps >= 100, "Expected >= 100 nonzero signature jumps, got {nonzero_jumps}");
    eprintln!("v6 O(1) GL SingleFlipProfile VERIFIED: {total_checked} crossings ({nonzero_jumps} nonzero jumps), 100% exact!");
}
