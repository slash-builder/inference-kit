//! The deprecated `AiKitError` is the same type as `InferenceKitError`, not a lookalike.
#![allow(deprecated)]

use std::any::TypeId;

#[test]
fn the_deprecated_alias_is_the_same_type() {
    assert_eq!(
        TypeId::of::<inference_kit::AiKitError>(),
        TypeId::of::<inference_kit::InferenceKitError>()
    );
    assert_eq!(
        TypeId::of::<inference_kit::error::AiKitError>(),
        TypeId::of::<inference_kit::error::InferenceKitError>()
    );
}

#[test]
fn a_value_of_one_name_is_accepted_where_the_other_is_expected() {
    fn takes_new(_: inference_kit::InferenceKitError) {}
    fn takes_old(_: inference_kit::AiKitError) {}
    let old = inference_kit::AiKitError::InvalidParams { reason: "a".into() };
    takes_new(old);
    let new = inference_kit::InferenceKitError::InvalidParams { reason: "b".into() };
    takes_old(new);
}

#[test]
fn the_result_alias_uses_the_new_name() {
    fn f() -> inference_kit::Result<()> {
        Err(inference_kit::InferenceKitError::InvalidParams { reason: "c".into() })
    }
    let r: Result<(), inference_kit::InferenceKitError> = f();
    assert!(r.is_err());
}
