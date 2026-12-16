//! Code written against the crate's earlier error type name, `AiKitError`, must keep compiling. This file names only the old type:
//! `use`, variant construction and matching through the alias, `impl` blocks and trait implementations on it, `?` conversions
//! and the `Result` alias. Every deprecation warning is allowed here because it is the thing being tested.
#![allow(deprecated)]

use inference_kit::error::AiKitError as ViaModule;
use inference_kit::AiKitError;

struct Local;

impl From<Local> for AiKitError {
    fn from(_: Local) -> Self {
        AiKitError::InvalidParams {
            reason: "from a local type".into(),
        }
    }
}

trait Describe {
    fn describe(&self) -> String;
}

impl Describe for AiKitError {
    fn describe(&self) -> String {
        format!("described: {self}")
    }
}

fn fails_with_the_old_name() -> Result<(), AiKitError> {
    Err(AiKitError::ModelNotFound {
        model_id: "m".into(),
    })
}

fn converts_with_question_mark() -> Result<(), AiKitError> {
    Err(Local)?;
    Ok(())
}

fn uses_the_result_alias() -> inference_kit::Result<u8> {
    Err(AiKitError::InferenceTimeout {
        model_id: "m".into(),
        timeout_ms: 5,
    })
}

#[test]
fn a_variant_is_built_and_matched_through_the_old_name() {
    match fails_with_the_old_name() {
        Err(AiKitError::ModelNotFound { model_id }) => assert_eq!(model_id, "m"),
        other => panic!("{other:?}"),
    }
    match uses_the_result_alias() {
        Err(AiKitError::InferenceTimeout { timeout_ms, .. }) => assert_eq!(timeout_ms, 5),
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_old_name_works_through_the_module_path_too() {
    let e: ViaModule = ViaModule::InvalidParams { reason: "x".into() };
    assert!(e.to_string().contains('x'));
}

#[test]
fn an_impl_block_and_a_trait_impl_on_the_old_name_apply_to_the_type() {
    assert_eq!(
        converts_with_question_mark().unwrap_err().describe(),
        "described: Invalid inference parameters: from a local type"
    );
    // an inherent method of the type is reachable through the alias
    let e = AiKitError::ModelNotFound {
        model_id: "m".into(),
    };
    let _ = e.to_inference_error_code();
}

#[test]
fn the_old_name_converts_to_a_boxed_error() {
    let boxed: Box<dyn std::error::Error> = Box::new(AiKitError::InvalidParams {
        reason: "boxed".into(),
    });
    assert!(boxed.to_string().contains("boxed"));
}
