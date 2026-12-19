//! Contract & wire-framing tests for the `benixos-inference` Kit service entry point.

use std::io::Cursor;

use inference_kit::kit_service::{serve_stream, InferenceKitService, OPS, REQUEST_VERSION};
use serde_json::Value;

fn encode_req(op: &str, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(2 + op.len() + payload.len());
    body.push(REQUEST_VERSION);
    body.push(op.len() as u8);
    body.extend_from_slice(op.as_bytes());
    body.extend_from_slice(payload);
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    frame
}

fn decode_replies(mut buf: &[u8]) -> Vec<Value> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        buf = &buf[4..];
        let v: Value = serde_json::from_slice(&buf[..len]).expect("valid json reply");
        out.push(v);
        buf = &buf[len..];
    }
    out
}

#[test]
fn mandatory_and_domain_ops_round_trip_over_framed_stream() {
    let mut wire = Vec::new();
    wire.extend_from_slice(&encode_req("describe", b""));
    wire.extend_from_slice(&encode_req("health", b""));
    wire.extend_from_slice(&encode_req("doctor.list", b""));
    wire.extend_from_slice(&encode_req("doctor.run", br#"{"id":"router-ready"}"#));
    wire.extend_from_slice(&encode_req("backends.list", b""));
    wire.extend_from_slice(&encode_req(
        "route.classify",
        br#"{"prompt":"write a rust function"}"#,
    ));
    wire.extend_from_slice(&encode_req("unknown.op", b""));
    wire.extend_from_slice(&encode_req("shutdown", br#"{"grace_ms":5000}"#));

    let mut reader = Cursor::new(wire);
    let mut out = Vec::new();
    let mut svc = InferenceKitService::new();
    serve_stream(&mut reader, &mut out, &mut svc).expect("serve stream");

    let replies = decode_replies(&out);
    assert_eq!(replies.len(), 8);

    // 1. describe
    assert_eq!(replies[0]["status"], "ok");
    assert_eq!(replies[0]["op"], "describe");
    assert_eq!(replies[0]["data"]["kit"], "inference");
    assert_eq!(replies[0]["data"]["benixos"], "0.2");
    assert_eq!(replies[0]["data"]["hearth"], "benixos.inference/1");
    let ops: Vec<&str> = replies[0]["data"]["ops"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(ops, OPS);

    // 2. health
    assert_eq!(replies[1]["data"]["status"], "ok");

    // 3. doctor.list
    assert_eq!(replies[2]["data"]["checks"].as_array().unwrap().len(), 2);

    // 4. doctor.run
    assert_eq!(replies[3]["data"]["status"], "pass");

    // 5. backends.list
    assert!(replies[4]["data"]["backends"].is_array());

    // 6. route.classify
    assert_eq!(replies[5]["status"], "ok");
    assert!(replies[5]["data"]["task_class"].is_string());

    // 7. unknown op
    assert_eq!(replies[6]["status"], "error");
    assert_eq!(replies[6]["code"], "unknown_op");

    // 8. shutdown
    assert_eq!(replies[7]["status"], "ok");
    assert_eq!(replies[7]["data"]["ok"], true);
    assert_eq!(replies[7]["data"]["grace_ms"], 5000);
}
