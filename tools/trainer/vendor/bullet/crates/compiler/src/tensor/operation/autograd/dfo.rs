use std::fmt;

use crate::tensor::{DType, DValue, IRTrace, Size, TNode, TType, operation::Unary};

use super::{CustomAutograd, CustomAutogradOp};

pub trait DiffableFromOutput: fmt::Debug + PartialEq + 'static {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace>;

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace>;
}

#[derive(Debug, PartialEq)]
pub struct DiffableFromOutputOp<T: DiffableFromOutput>(pub T, pub DType, pub Size);

impl<T: DiffableFromOutput> CustomAutograd for DiffableFromOutputOp<T> {
    fn opname(&self) -> String {
        format!("diffable-from-output.{:?}", self.0).to_lowercase()
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.2, self.1)]
    }

    fn forward<'a>(&self, inputs: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        let [input] = inputs[..] else { return Err("Invalid number of inputs!".into()) };
        self.0.forward(input).map(|x| vec![x])
    }

    fn backward<'a>(&self, inputs: Vec<TNode<'a>>, output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        let [input] = inputs[..] else { return Err("Invalid number of inputs!".into()) };
        let [grad] = output_grads[..] else { return Err("Invalid number of output grads!".into()) };

        let output = self.0.forward(input)?;

        match self.0.backward(output) {
            Ok(x) => Ok(vec![(grad * x)?]),
            Err(e) => Err(e),
        }
    }

    fn equals(&self, other: &CustomAutogradOp) -> bool {
        if let Some(other) = other.downcast() { self == other } else { false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReLU;
impl DiffableFromOutput for ReLU {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let zero = DValue::zero(input.ty().dtype());
        let zero = input.builder().scalar(zero, input.ty().size());
        input.max(zero)
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        output.unary(Unary::IsPositive)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CReLU;
impl DiffableFromOutput for CReLU {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let one = DValue::one(input.ty().dtype());
        let one = input.builder().scalar(one, input.ty().size());
        ReLU.forward(input)?.min(one)
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let one = DValue::one(output.ty().dtype());
        let one = output.builder().scalar(one, output.ty().size());
        ReLU.backward(output)? * (one - output)?.unary(Unary::IsPositive)?
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SCReLU;
impl DiffableFromOutput for SCReLU {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let crelu = CReLU.forward(input)?;
        crelu * crelu
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let half = (CReLU.backward(output)? * output.sqrt()?)?;
        half + half
    }
}

// FunComp's change (test 255, 2026-11-24): SCReLU with a leak in its gradient alone. The forward is SCReLU's exactly
// (so a net trains and saves as before and the engine is unchanged); the backward is SCReLU's 2 x sqrt(output) on
// (0, 1) plus the leak where the output is 0 or 1, so a neuron off (or saturated) on every position still receives
// the gradient a slope of `leak` would give and can come back, where SCReLU's gives it nothing (family R and A nets
// ended with 10-17% of layer1 dead despite four revivals; decay then zeroes the rows).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeakySCReLU(pub f32);
impl DiffableFromOutput for LeakySCReLU {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        SCReLU.forward(input)
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let size = output.ty().size();
        let one = output.builder().scalar(DValue::one(output.ty().dtype()), size);
        let inside = output.unary(Unary::IsPositive)? * (one - output)?.unary(Unary::IsPositive)?;
        let leak = output.builder().scalar(DValue::F32(self.0), size);
        let outside = ((one - inside?)? * leak)?;
        SCReLU.backward(output)? + outside
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SqrReLU;
impl DiffableFromOutput for SqrReLU {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let relu = ReLU.forward(input)?;
        relu * relu
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let half = (ReLU.backward(output)? * output.sqrt()?)?;
        half + half
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sigmoid;
impl DiffableFromOutput for Sigmoid {
    fn forward<'a>(&self, input: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let one = DValue::one(input.ty().dtype());
        let one = input.builder().scalar(one, input.ty().size());
        (one + (-input)?.exp()?)?.unary(Unary::Reciprocal)
    }

    fn backward<'a>(&self, output: TNode<'a>) -> Result<TNode<'a>, IRTrace> {
        let one = DValue::one(output.ty().dtype());
        let one = output.builder().scalar(one, output.ty().size());
        output * (one - output)?
    }
}
