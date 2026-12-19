//! A small C-style interface for WebAssembly, used by the browser playground.
//!
//! The page writes matrices of `f32` into a shared buffer and calls one
//! function per operation; results come back in the same buffer. Only built
//! for `wasm32`, so the library itself is unchanged.
//!
//! Buffer layout (row-major, up to 4×4 each):
//! - `A` at `buf[0..16]`, `B` at `buf[16..32]`
//! - the result at `buf[32..48]`
#![allow(missing_docs)]

use crate::{Matrix, Vector};

static mut BUF: [f32; 48] = [0.0; 48];

fn read(offset: usize, rows: usize, cols: usize) -> Matrix<f32> {
    // SAFETY: wasm is single-threaded and the page only touches BUF between calls.
    let buf = unsafe { &*core::ptr::addr_of!(BUF) };
    Matrix::new(
        (0..rows)
            .map(|r| (0..cols).map(|c| buf[offset + r * cols + c]).collect())
            .collect(),
    )
}

fn write(m: &Matrix<f32>) {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(BUF) };
    let cols = m.cols();
    for (r, row) in m.data.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            buf[32 + r * cols + c] = *v;
        }
    }
}

fn ok(rows: usize, cols: usize) -> bool {
    (1..=4).contains(&rows) && (1..=4).contains(&cols)
}

/// Address of the shared buffer.
#[no_mangle]
pub extern "C" fn buffer() -> *mut f32 {
    core::ptr::addr_of_mut!(BUF) as *mut f32
}

/// Reduced row echelon form of A into the result.
#[no_mangle]
pub extern "C" fn row_echelon(rows: usize, cols: usize) -> i32 {
    if !ok(rows, cols) {
        return -1;
    }
    write(&read(0, rows, cols).row_echelon());
    0
}

/// Determinant of a square A (NaN when A is not square).
#[no_mangle]
pub extern "C" fn determinant(n: usize) -> f32 {
    if !ok(n, n) {
        return f32::NAN;
    }
    read(0, n, n).determinant()
}

/// Inverse of a square A into the result: 0 done, 1 singular, -1 bad size.
#[no_mangle]
pub extern "C" fn inverse(n: usize) -> i32 {
    if !ok(n, n) {
        return -1;
    }
    match read(0, n, n).inverse() {
        Ok(m) => {
            write(&m);
            0
        }
        Err(_) => 1,
    }
}

#[no_mangle]
pub extern "C" fn rank(rows: usize, cols: usize) -> i32 {
    if !ok(rows, cols) {
        return -1;
    }
    read(0, rows, cols).rank() as i32
}

#[no_mangle]
pub extern "C" fn trace(n: usize) -> f32 {
    if !ok(n, n) {
        return f32::NAN;
    }
    read(0, n, n).trace()
}

/// Transpose of A into the result (cols × rows).
#[no_mangle]
pub extern "C" fn transpose(rows: usize, cols: usize) -> i32 {
    if !ok(rows, cols) {
        return -1;
    }
    write(&read(0, rows, cols).transpose());
    0
}

/// A (rows × inner) times B (inner × cols) into the result.
#[no_mangle]
pub extern "C" fn mul_mat(rows: usize, inner: usize, cols: usize) -> i32 {
    if !ok(rows, inner) || !ok(inner, cols) {
        return -1;
    }
    write(&read(0, rows, inner).mul_mat(&read(16, inner, cols)));
    0
}

/// A (rows × cols) times the vector in B's first `cols` entries, into the result.
#[no_mangle]
pub extern "C" fn mul_vec(rows: usize, cols: usize) -> i32 {
    if !ok(rows, cols) {
        return -1;
    }
    let buf = unsafe { &*core::ptr::addr_of!(BUF) };
    let v = Vector::new(buf[16..16 + cols].to_vec());
    let out = read(0, rows, cols).mul_vec(&v);
    let res = unsafe { &mut *core::ptr::addr_of_mut!(BUF) };
    for (i, x) in out.data.iter().enumerate() {
        res[32 + i] = *x;
    }
    0
}
