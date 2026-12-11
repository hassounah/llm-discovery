//! T13, the trait half: the traits work as trait objects, the futures they return are `Send` (so a caller can
//! spawn them), and the concrete clients, the mocks and a caller's own type all satisfy them.
//!
//! `external_construct.rs` covers building every public type and implementing both traits with only their
//! required methods; this file covers using them the way an application does.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::sync::Arc;

use llm_discovery_client::mock::{MockChatModel, MockEmbeddingModel};
use llm_discovery_client::{
    AiMessage, ChatClient, ChatModel, ChatModelExt, ChatRequest, ChatResponse, EmbeddingClient,
    EmbeddingModel, EmbeddingModelExt, Embeddings, FinishReason,
};

fn is_send<T: Send>(_: &T) {}

fn reply(text: &str) -> ChatResponse {
    ChatResponse::new(AiMessage::new(text), FinishReason::Stop)
}

/// Every client type is usable as a trait object, and a trait object is `Send + Sync`.
fn takes_chat(_: &(dyn ChatModel + Send + Sync)) {}
fn takes_embedding(_: &(dyn EmbeddingModel + Send + Sync)) {}

#[test]
fn the_concrete_clients_and_mocks_coerce_to_trait_objects() {
    fn coerce_chat(client: &ChatClient, mock: &MockChatModel) {
        takes_chat(client);
        takes_chat(mock);
    }
    fn coerce_embedding(client: &EmbeddingClient, mock: &MockEmbeddingModel) {
        takes_embedding(client);
        takes_embedding(mock);
    }
    // Compiling is the test; the functions are never called with live clients.
    let _ = (coerce_chat, coerce_embedding);
}

#[tokio::test]
async fn the_futures_and_streams_are_send_for_every_receiver() {
    let mock = MockChatModel::new("m")
        .reply(reply("one"))
        .reply(reply("two"));
    // Through the trait.
    let future = ChatModel::chat(&mock, ChatRequest::from("hi"));
    is_send(&future);
    assert_eq!(future.await.expect("a reply").text(), "one");
    // Through the extension trait.
    let future = mock.invoke("hi");
    is_send(&future);
    assert_eq!(future.await.expect("a message").text, "two");
    // The stream, and its helpers.
    let stream = mock.stream(ChatRequest::from("hi"));
    is_send(&stream);

    let embedder = MockEmbeddingModel::new("e").reply(Embeddings::new(vec![vec![0.5, 0.5]]));
    let future = embedder.embed_texts(vec!["a".to_owned()]);
    is_send(&future);
    assert_eq!(future.await.expect("vectors").len(), 1);
}

#[tokio::test]
async fn a_shared_trait_object_works_across_spawned_tasks() {
    let model: Arc<dyn ChatModel> =
        Arc::new(MockChatModel::new("m").reply(reply("a")).reply(reply("b")));
    let mut tasks = Vec::new();
    for _ in 0..2 {
        let model = Arc::clone(&model);
        tasks.push(tokio::spawn(async move {
            model
                .chat(ChatRequest::from("hi"))
                .await
                .map(|r| r.text().to_owned())
        }));
    }
    let mut texts = Vec::new();
    for task in tasks {
        texts.push(task.await.expect("the task ran").expect("a reply"));
    }
    texts.sort();
    assert_eq!(texts, ["a", "b"]);
}

#[tokio::test]
async fn the_extension_helpers_work_on_a_boxed_trait_object() {
    let model: Box<dyn ChatModel> = Box::new(MockChatModel::new("m").reply(reply("boxed")));
    // `ChatModelExt` is implemented for `dyn ChatModel` too (it is blanket-implemented, `?Sized`).
    let message = model.invoke("hi").await.expect("a message");
    assert_eq!(message.text, "boxed");
    assert_eq!(model.model_id(), "m");
    assert_eq!(model.describe().model_id, "m");

    let embedder: Box<dyn EmbeddingModel> =
        Box::new(MockEmbeddingModel::new("e").reply(Embeddings::new(vec![vec![1.0]])));
    assert_eq!(
        embedder
            .embed_texts(vec!["x".to_owned()])
            .await
            .expect("vectors")
            .len(),
        1
    );
    assert_eq!(embedder.describe().model_id, "e");
}
