bullet (github.com/jw1912/bullet, MIT, its LICENSE beside it), revision c004ebf, the trainer's dependency, vendored
for two changes marked "FunComp's change" (2026-10-24, family W's side block): `crates/bullet_lib/src/game/inputs.rs`
gives `SparseInputType` optional side inputs (`side_num_inputs`, `side_max_active`, `map_side_features`), and
`crates/bullet_lib/src/value.rs` fills them as the sparse inputs `side_stm` and `side_nstm` when there are any. Since
2026-10-30 up to three such sets (`side_sets`, `side_set_inputs`, `side_set_max_active`, `map_side_set_features`; the
single-set methods are set 0's), the others as `side1_stm`, `side1_nstm`, `side2_stm` and `side2_nstm`: the material
network and the threat block in one net, for example.
Cargo.toml's [patch] points the git dependency here.

Since 2026-11-24 (test 253) a third: `crates/gpu/src/sortedbwd.rs` (with a line each in `gpu/src/lib.rs` and `gpu/src/function.rs`), a pass before fusion that replaces the sparse backward (`SparseMatmulBwdMulti`) with four kernels: rows active in more than `FUNCOMP_SPARSE_HOT` positions a batch (default 256) keep bullet's atomic adds, each rarer row is summed by one block over its positions and stored once (the rare rows' adds missed L2 one value at a time). `FUNCOMP_SPARSE_HOT=0` restores bullet's kernel; `FUNCOMP_SPARSE_DEBUG` lists the sparse ops it sees.
