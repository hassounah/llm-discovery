A sandbox for the file paths a model gives you.

`fs_sandbox` turns an untrusted path into one of three things: a policy-side [`Checked`] that says where the path
stands and which grants can be offered, an open [`SandboxFile`] or [`SandboxDir`] held on file descriptors, or an
atomic write. The policy side and the tool side both apply the same lexical rules. The tool side then resolves the
path on held fds, refuses links on every part of it, and enforces a fixed deny set before any syscall runs.

Switch it on with the `fs-sandbox` feature.

# Example

The first thing most callers need is the whole round trip: build a sandbox, check a path in the policy, ask the
person when the answer is not a plain yes, then open, read and write in the tool.

```no_run
#![deny(warnings)]
use llm_discovery_agent_core::fs_sandbox::{
    Access, AllowedEntry, CanonicalDir, Expect, Sandbox, SandboxError, Standing, WriteOptions,
};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let project = tempfile::tempdir()?;
    std::fs::write(project.path().join("notes.txt"), b"hello")?;

    // 1. Build. The app names its own dirs with `protect`; they are never accessible.
    let dir = CanonicalDir::new(project.path())?;
    let sandbox = Sandbox::builder(dir.clone())
        .entry(AllowedEntry::new(dir, Access::ReadWrite))
        .protect(project.path().join(".my-app"))
        .build()?;

    // 2. Policy: `check` blocks, so it runs on a blocking thread, on a cheap clone.
    let policy = sandbox.clone();
    let checked = tokio::task::spawn_blocking(move || policy.check("notes.txt", Access::Read)).await?;

    // 3. Decide. An error is a Deny with the refusal text for the model.
    let checked = match checked {
        Ok(checked) => checked,
        Err(refusal) => {
            println!("deny: {refusal}");
            return Ok(());
        }
    };

    // 4. Ask when the path is not plainly allowed. "Once" binds this exact target.
    let tool = match checked.standing() {
        Standing::Allowed => sandbox.clone(),
        // `NeedsWrite`, `Outside` or any later variant: a wildcard arm must Ask or Deny, never Allow.
        _ => sandbox.with_grant(&checked.grant_once()),
    };

    // 5. Tool: open on held fds, then read at most 8 MiB.
    let reader = tool.clone();
    let (stamp, bytes) = tokio::task::spawn_blocking(move || {
        let mut file = reader.open_file("notes.txt")?;
        let read = file.read_capped(8 * 1024 * 1024)?;
        Ok::<_, SandboxError>((file.stamp(), read.bytes))
    })
    .await??;

    // 6. Write back, only if the file is still the one that was read.
    let options = WriteOptions::new().with_expect(Expect::Unchanged(stamp));
    let report = tokio::task::spawn_blocking(move || {
        tool.write_file("notes.txt", &[bytes.as_slice(), b" world".as_slice()].concat(), &options)
    })
    .await??;
    println!("{:?}", report.outcome);
    Ok(())
}
```

# Words

The model reads *folder*; the API says *dir*.

| Term | Meaning |
|---|---|
| entry | an allowed directory ([`AllowedEntry`]); the only word for one in the API |
| anchor | the dir that relative paths join (the launch dir); it need not be an entry |
| grant | a per-call permission ([`Grant`]) made from a [`Checked`]; scope `Target` (exact) or `Dir` (subtree) |
| covering dir | [`Checked::dir`]: the canonical nearest existing directory of the target |
| canonical form | the real path, with links resolved, as UTF-8, with its identity taken from an open fd |
| denied | hit by the fixed hard-deny set ([`SandboxErrorKind::Denied`]); never askable |
| refused | the one verb in model-facing messages, for every error |
| outside | in no entry ([`Standing::Outside`]); askable |

This page is checked by the `Docs` job with `broken_intra_doc_links`, so every link above must resolve.
