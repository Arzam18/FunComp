// FunComp's change (test 253, 2026-11-24): the sparse backward by input rows.
//
// bullet's sparse backward (`SparseMatmulBwdMulti`, lowered to the pointwise SpMMT) gives every (position, hidden
// unit) a thread that atomically adds its gradient into the weight gradient's row for each of the position's active
// inputs. Rows active in many positions stay in L2 and their adds are cheap; rows active in a few positions a batch
// (family R's long tail) miss L2 on every add, so each add fetches the row from memory for one value. Test 252/253:
// on t203-r's plateau that tail is 35% of the adds and about 90% of the kernel's time.
//
// This pass replaces the op, when its inner products share rows and stride (each its own offset), with four kernels:
//   1. count:   each input row's activations in the batch (all views);
//   2. offsets: an exclusive scan of the counts of the rare rows (count <= the hot threshold);
//   3. scatter: each rare row's (view, position) entries gathered under its offset;
//   4. main:    hot rows as before (one thread a position and unit, atomic adds, zero gradients skipped); each rare
//               row by one block that sums its positions' gradient rows and stores the result once, no atomics.
// The gradients are the same sums in another order (floating-point rounding differs, as between two atomic runs).
// FUNCOMP_SPARSE_HOT sets the hot threshold (activations a batch above which a row keeps the atomic path; default
// 256); FUNCOMP_SPARSE_HOT=0 turns the pass off (bullet's own kernel).

use std::{
    collections::BTreeSet,
    fmt::Write,
    sync::atomic::{AtomicUsize, Ordering},
};

use bullet_compiler::tensor::{DType, IRTrace, TType, TensorIR, operation::SparseMatmulBwdMulti, transform::IRTransform};

use crate::{
    kernel::KernelSrc,
    runtime::{DeviceProps, Dialect, Dim3},
};

pub fn hot_threshold() -> usize {
    std::env::var("FUNCOMP_SPARSE_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256)
}

#[derive(Clone, Debug)]
pub struct SortedSparseBwd(pub DeviceProps);

struct Shape {
    batch: usize,
    rows: usize,
    cols: usize,
    stride: usize,
    offsets: Vec<usize>,
    nnz: Vec<usize>,
    hot: usize,
}

impl IRTransform for SortedSparseBwd {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        let hot = hot_threshold();
        if hot == 0 || self.0.dialect() != Dialect::CudaHip {
            return Ok(());
        }

        let debug = std::env::var("FUNCOMP_SPARSE_DEBUG").is_ok();
        for op in ir.operations() {
            if debug && op.data().opname().contains("sparse") {
                eprintln!("sortedbwd: {}", op.data().opname());
            }
            let Some(bwd) = op.data().downcast::<SparseMatmulBwdMulti>() else { continue };
            let inner = bwd.inner();
            let first = inner[0].0;
            let uniform = inner.iter().all(|b| b.0.stride() == first.stride() && b.0.rows() == first.rows());
            if !uniform || bwd.dtype() != DType::F32 {
                if debug {
                    eprintln!("sortedbwd: rows or strides differ, or not f32");
                }
                continue;
            }

            let s = Shape {
                batch: first.batch().get(),
                rows: first.rows().get(),
                cols: first.cols().get(),
                stride: first.stride().get(),
                offsets: inner.iter().map(|b| b.0.offset()).collect(),
                nnz: inner.iter().map(|b| b.0.nnz().get()).collect(),
                hot,
            };

            let n = inner.len();
            let grads: Vec<_> = op.inputs().iter().step_by(2).copied().collect();
            let indices: Vec<_> = op.inputs().iter().skip(1).step_by(2).copied().collect();
            assert_eq!(grads.len(), n);
            assert_eq!(indices.len(), n);

            let id = COUNT.fetch_add(1, Ordering::Relaxed);

            let count = ir.add_op(&indices, Ok::<_, IRTrace>(count_kernel(&s, id)))?[0];
            let offsets = ir.add_op([count], Ok::<_, IRTrace>(offsets_kernel(&s, id)))?[0];
            let mut scatter_inputs = indices.clone();
            scatter_inputs.extend([count, offsets]);
            let scattered = ir.add_op(&scatter_inputs, Ok::<_, IRTrace>(scatter_kernel(&s, id)))?;
            let mut main_inputs = grads.clone();
            main_inputs.extend(indices.iter().copied());
            main_inputs.extend([count, offsets, scattered[0], scattered[1]]);
            let new_out = ir.add_op(&main_inputs, Ok::<_, IRTrace>(main_kernel(&s, id)))?[0];

            ir.swap_outputs(new_out, op.outputs()[0])?;
            ir.remove_op(op.id())?;
        }

        Ok(())
    }
}

static COUNT: AtomicUsize = AtomicUsize::new(0);

fn i32s(size: usize) -> TType {
    TType::new(size, DType::I32)
}

fn f32s(size: usize) -> TType {
    TType::new(size, DType::F32)
}

/// Kernel parameters: the inputs in order, then the outputs.
fn args(inputs: usize, outputs: usize) -> Vec<(usize, bool)> {
    (0..inputs).map(|i| (i, true)).chain((0..outputs).map(|o| (o, false))).collect()
}

/// `switch (k)` selecting view k's index pointer and its nnz.
fn select_view(s: &Shape) -> String {
    let mut src = String::from("const int* idx; int nnz;\n    switch (k) {\n");
    for (k, nnz) in s.nnz.iter().enumerate() {
        writeln!(src, "        case {k}: idx = idx{k} + (long long)b * {nnz}; nnz = {nnz}; break;").unwrap();
    }
    src.push_str("        default: return;\n    }");
    src
}

fn params(prefix: &str, ty: &str, n: usize) -> String {
    (0..n).map(|k| format!("{ty}* {prefix}{k}")).collect::<Vec<_>>().join(", ")
}

unsafe fn kernel(
    name: String,
    source: String,
    inputs: Vec<TType>,
    outputs: Vec<TType>,
    zero: &[usize],
    blocks: usize,
    threads: u32,
) -> KernelSrc {
    let arg_order = args(inputs.len(), outputs.len());
    let gdim = Dim3 { x: blocks.try_into().unwrap(), y: 1, z: 1 };
    unsafe { KernelSrc::new(inputs, outputs, name, source, arg_order, zero.iter().copied().collect::<BTreeSet<_>>(), gdim, threads, 0) }
}

fn count_kernel(s: &Shape, id: usize) -> KernelSrc {
    let n = s.nnz.len();
    let name = format!("funcomp_sbwd_count{id}");
    let source = format!(
        "extern \"C\" __global__ void {name}({}, int* count) {{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= {views}) return;
    const int k = t / {batch};
    const int b = t % {batch};
    {select}
    for (int i = 0; i < nnz; i++) {{
        const int j = idx[i];
        if (j < 0 || j >= {cols}) break;
        atomicAdd(count + j, 1);
    }}
}}",
        params("idx", "const int", n),
        views = n * s.batch,
        batch = s.batch,
        cols = s.cols,
        select = select_view(s),
    );
    let inputs = s.nnz.iter().map(|&z| i32s(s.batch * z)).collect();
    unsafe { kernel(name, source, inputs, vec![i32s(s.cols)], &[0], (n * s.batch).div_ceil(256), 256) }
}

fn offsets_kernel(s: &Shape, id: usize) -> KernelSrc {
    let name = format!("funcomp_sbwd_offsets{id}");
    let per = s.cols.div_ceil(1024);
    let source = format!(
        "extern \"C\" __global__ void {name}(const int* count, int* offsets) {{
    __shared__ int part[1024];
    const int t = threadIdx.x;
    const int lo = t * {per};
    const int hi = min(lo + {per}, {cols});
    int sum = 0;
    for (int j = lo; j < hi; j++) {{ const int c = count[j]; sum += c <= {hot} ? c : 0; }}
    part[t] = sum;
    __syncthreads();
    for (int d = 1; d < 1024; d <<= 1) {{
        const int v = t >= d ? part[t - d] : 0;
        __syncthreads();
        part[t] += v;
        __syncthreads();
    }}
    int run = t == 0 ? 0 : part[t - 1];
    for (int j = lo; j < hi; j++) {{ offsets[j] = run; const int c = count[j]; run += c <= {hot} ? c : 0; }}
    if (t == 1023) offsets[{cols}] = part[1023];
}}",
        cols = s.cols,
        hot = s.hot,
    );
    unsafe { kernel(name, source, vec![i32s(s.cols)], vec![i32s(s.cols + 1)], &[], 1, 1024) }
}

fn entries(s: &Shape) -> usize {
    s.nnz.iter().map(|z| s.batch * z).sum()
}

fn scatter_kernel(s: &Shape, id: usize) -> KernelSrc {
    let n = s.nnz.len();
    let name = format!("funcomp_sbwd_scatter{id}");
    let source = format!(
        "extern \"C\" __global__ void {name}({}, const int* count, const int* offsets, int* pairs, int* cursor) {{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= {views}) return;
    const int k = t / {batch};
    const int b = t % {batch};
    {select}
    for (int i = 0; i < nnz; i++) {{
        const int j = idx[i];
        if (j < 0 || j >= {cols}) break;
        if (count[j] <= {hot}) pairs[offsets[j] + atomicAdd(cursor + j, 1)] = t;
    }}
}}",
        params("idx", "const int", n),
        views = n * s.batch,
        batch = s.batch,
        cols = s.cols,
        hot = s.hot,
        select = select_view(s),
    );
    let mut inputs: Vec<_> = s.nnz.iter().map(|&z| i32s(s.batch * z)).collect();
    inputs.extend([i32s(s.cols), i32s(s.cols + 1)]);
    unsafe { kernel(name, source, inputs, vec![i32s(entries(s)), i32s(s.cols)], &[1], (n * s.batch).div_ceil(256), 256) }
}

fn main_kernel(s: &Shape, id: usize) -> KernelSrc {
    let n = s.nnz.len();
    let name = format!("funcomp_sbwd_main{id}");
    let units = n * s.batch * s.rows;
    let hot_blocks = units.div_ceil(256);
    let per = s.stride.div_ceil(256);
    let mut grad_of = String::from("const float* g; int off;\n            switch (e / ");
    write!(grad_of, "{}) {{\n", s.batch).unwrap();
    for (k, off) in s.offsets.iter().enumerate() {
        writeln!(grad_of, "                case {k}: g = grad{k}; off = {off}; break;").unwrap();
    }
    grad_of.push_str("                default: g = grad0; off = 0;\n            }");
    let source = format!(
        "extern \"C\" __global__ void {name}({}, {}, const int* count, const int* offsets, const int* pairs, const int* cursor, float* out) {{
    if (blockIdx.x < {hot_blocks}) {{
        const long long t = (long long)blockIdx.x * 256 + threadIdx.x;
        if (t >= {units}) return;
        const int k = (int)(t / {view_units});
        const int rem = (int)(t % {view_units});
        const int b = rem / {rows};
        const int r = rem % {rows};
        const float* gk; int off;
        switch (k) {{ {grad_cases} default: return; }}
        const float g = gk[rem];
        if (g == 0) return;
        {select}
        for (int i = 0; i < nnz; i++) {{
            const int j = idx[i];
            if (j < 0 || j >= {cols}) break;
            if (count[j] > {hot}) atomicAdd(out + (long long)j * {stride} + off + r, g);
        }}
    }} else {{
        const int j = blockIdx.x - {hot_blocks};
        const int c = count[j];
        if (c == 0 || c > {hot}) return;
        const int start = offsets[j];
        float acc[{per}];
        #pragma unroll
        for (int q = 0; q < {per}; q++) acc[q] = 0.0f;
        #pragma unroll 4
        for (int p = start; p < start + c; p++) {{
            const int e = pairs[p];
            {grad_of}
            g += (long long)(e % {batch}) * {rows};
            #pragma unroll
            for (int q = 0; q < {per}; q++) {{
                const int c = threadIdx.x + 256 * q;
                const int r = c - off;
                if (c < {stride} && r >= 0 && r < {rows}) acc[q] += g[r];
            }}
        }}
        #pragma unroll
        for (int q = 0; q < {per}; q++) {{
            const int c = threadIdx.x + 256 * q;
            if (c < {stride}) out[(long long)j * {stride} + c] = acc[q];
        }}
    }}
}}",
        params("grad", "const float", n),
        params("idx", "const int", n),
        view_units = s.batch * s.rows,
        rows = s.rows,
        batch = s.batch,
        cols = s.cols,
        stride = s.stride,
        hot = s.hot,
        grad_cases = s
            .offsets
            .iter()
            .enumerate()
            .map(|(k, o)| format!("case {k}: gk = grad{k}; off = {o}; break;"))
            .collect::<Vec<_>>()
            .join(" "),
        select = select_view(s).replace("\n    ", "\n        "),
    );
    let mut inputs: Vec<_> = (0..n).map(|_| f32s(s.batch * s.rows)).collect();
    inputs.extend(s.nnz.iter().map(|&z| i32s(s.batch * z)));
    inputs.extend([i32s(s.cols), i32s(s.cols + 1), i32s(entries(s)), i32s(s.cols)]);
    unsafe { kernel(name, source, inputs, vec![f32s(s.stride * s.cols)], &[0], hot_blocks + s.cols, 256) }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::sync::Arc;

    use bullet_compiler::tensor::{
        DType, OpType, TType, TValue, TensorIR,
        operation::{SparseMatmul, SparseMatmulBwd, SparseMatmulBwdMulti},
    };

    use crate::{
        buffer::Buffer,
        function::Function,
        runtime::{Device, cuda::Cuda},
    };

    // The GPU result against the op's own CPU evaluation, -1 padding and a few hot rows, for thresholds sending
    // everything rare, a mix, and everything hot. Two shapes: two views with different nnz, rows not a multiple of
    // 256, a stride and an offset; and the trainer's split accumulator (four products, offsets 0 and half the stride).
    #[test]
    fn matches_reference() {
        let device = Device::<Cuda>::new(0).unwrap();
        check(&device, 700, 300, 500, 312, &[(4, 30), (4, 20)]);
        check(&device, 600, 150, 400, 300, &[(0, 25), (150, 25), (0, 18), (150, 18)]);
        unsafe { std::env::remove_var("FUNCOMP_SPARSE_HOT") };
    }

    fn check(device: &Arc<Device<Cuda>>, batch: usize, rows: usize, cols: usize, stride: usize, parts: &[(usize, usize)]) {
        let mut seed = 12345u64 + parts.len() as u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut values = Vec::new();
        let mut multi: Option<SparseMatmulBwdMulti> = None;
        for &(offset, z) in parts {
            values.push(TValue::F32(
                (0..batch * rows).map(|_| if rand() % 3 == 0 { 0.0 } else { (rand() % 2001) as f32 / 1000.0 - 1.0 }).collect(),
            ));
            let mut idx = Vec::new();
            for _ in 0..batch {
                let len = (rand() as usize) % (z + 1);
                let mut seen = std::collections::BTreeSet::new();
                while seen.len() < len {
                    let j = if rand() % 2 == 0 { rand() % 8 } else { rand() % cols as u64 };
                    seen.insert(j as i32);
                }
                idx.extend(seen.iter().copied());
                idx.extend(std::iter::repeat_n(-1, z - len));
            }
            values.push(TValue::I32(idx));
            let bwd = SparseMatmulBwd(SparseMatmul::new(DType::F32, batch, rows, cols, stride, offset, z).unwrap());
            match &mut multi {
                Some(m) => m.push(bwd).unwrap(),
                None => multi = Some(SparseMatmulBwdMulti::new(bwd)),
            }
        }
        let multi = multi.unwrap();

        let mut expected = TValue::zeros(DType::F32, stride * cols);
        assert!(multi.evaluate(values.iter().collect(), vec![&mut expected]));

        for hot in ["1000000", "40", "1"] {
            // SAFETY: this test alone reads the variable in this process.
            unsafe { std::env::set_var("FUNCOMP_SPARSE_HOT", hot) };
            let mut ir = TensorIR::default();
            let nodes: Vec<_> = values.iter().map(|v| ir.add_input(TType::new(v.size(), v.dtype()))).collect();
            let out = ir.add_op(&nodes, Ok::<_, bullet_compiler::tensor::IRTrace>(multi.clone())).unwrap()[0];
            ir.register_output(out);

            let before = super::COUNT.load(std::sync::atomic::Ordering::Relaxed);
            let mut func = Function::new(device.clone(), ir).unwrap();
            assert_eq!(super::COUNT.load(std::sync::atomic::Ordering::Relaxed), before + 1, "the pass didn't apply");
            func.prealloc().unwrap();
            let stream = device.new_stream().unwrap();
            let mut bufs = std::collections::BTreeMap::new();
            for (v, &node) in values.iter().zip(&nodes) {
                bufs.insert(node, Buffer::from_host(device, v).unwrap());
            }
            let out_buf = Buffer::from_host(device, &TValue::F32(vec![7.0; stride * cols])).unwrap();
            bufs.insert(out, out_buf.clone());
            func.execute(stream.clone(), &bufs).unwrap().value().unwrap();

            let (TValue::F32(got), TValue::F32(want)) = (out_buf.to_host().unwrap(), &expected) else { panic!() };
            let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst < 1e-3, "{parts:?} hot {hot}: worst difference {worst}");
        }
    }
}
