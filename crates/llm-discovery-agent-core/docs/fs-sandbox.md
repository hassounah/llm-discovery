A sandbox for the file paths a model gives you.

`fs_sandbox` turns an untrusted path into one of three things: a policy-side [`Checked`] that says where the path
stands and which grants can be offered, an open [`SandboxFile`] or [`SandboxDir`] held on file descriptors, or an
atomic write. The policy side and the tool side both apply the same lexical rules. The tool side then resolves the
path on held fds, refuses links on every part of it, and enforces a fixed deny set before any syscall runs. That is
the unix story; Windows has no fd-relative open and is best-effort (see Platforms).

Switch it on with the `fs-sandbox` feature.

# Example

The first thing most callers need is the whole round trip: build a sandbox, check a path in the policy, ask the
person when the answer is not a plain yes, then open, read and write in the tool.

```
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

    // 2. Policy: `check` blocks, so it runs on a blocking thread, on a cheap clone. This tool reads and then
    //    writes, so it checks with the strongest access the whole call needs: `ReadWrite`.
    let policy = sandbox.clone();
    let checked =
        tokio::task::spawn_blocking(move || policy.check("notes.txt", Access::ReadWrite)).await?;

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
        _ => sandbox.with_grant(&checked.grant_once())?,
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
| refused | the verb of a refusal in model-facing messages; an operational error (`NotFound`, `Changed`, `AlreadyExists`, `RootChanged`, `NotEmpty`, `Stopped`, `Io`) says what happened instead |
| outside | in no entry ([`Standing::Outside`]); askable |

Every link on this page is resolved when the docs are built, so a link that points nowhere fails the build.

# Situations

What each call says about a path, and what a caller usually does with it.

| Situation | [`Sandbox::check`] | Tool (no grant) | Usual verdict |
|---|---|---|---|
| inside an entry that covers the need | `Ok(Allowed)` | Ok | Allow |
| write inside a `Read` entry | `Ok(NeedsWrite)` | `ReadOnly` | Ask ([`Checked::grant_once`]; [`Checked::grant_dir`] when it is `Some`) |
| in no entry (any links in the prefix) | `Ok(Outside)`, canonical `dir` and `display` | `NotAllowed` | Ask, or Deny naming [`Checked::suggestion`] when it is `Some` |
| below an entry, through a link | `Err(Symlink)` | `Symlink` | Deny |
| in the fixed deny set, as written or in canonical form | `Err(Denied(kind))` | `Denied(kind)` | Deny |
| bad shape or syntax | `Err(..)` | the same | Deny |
| any future [`Standing`] or [`SandboxErrorKind`] | | | Ask or Deny, never Allow |

# Which call

| Call | `check` with | Use |
|---|---|---|
| `check` | | in the policy, through `spawn_blocking` on a cloned sandbox |
| `open_file` + `read_capped` or `read_range` | `Read` | read tools |
| `open_dir` + `entries` | `Read` | list and search tools |
| `write_file` | `ReadWrite` | write tools |
| `open_file`, then `write_file` | `ReadWrite` | an edit: it needs the strongest access of its two halves |
| `with_grant` | | in the tool, before any of the above, when the app holds a grant for this call |
| [`Sandbox::check_remove`] | `ReadWrite` | in the policy, for a delete: decides, asks no one, never follows the final name |
| [`Sandbox::check_move`] | `ReadWrite` on both sides | in the policy, for a move: two paths, and the error text names the side |
| [`Sandbox::remove`] | `ReadWrite` | in the tool, to delete a file, a link (the link only) or an empty folder |
| [`Sandbox::rename`] | `ReadWrite` on both sides | in the tool, to move or rename a file, a link or a folder; never replaces a name it did not see |
| [`Sandbox::with_guarded`] | | in the policy, before `check_move` and `check_remove`: folders that a live grant covers, which a move or delete may not take apart |

The `check with` column is the `need` to pass to [`Sandbox::check`]. Check with the access the whole call needs, so
the person is asked once and the answer covers both halves of an edit. `read_capped` moves the position of the
file, so a second call goes on where the first stopped; [`SandboxFile::read_range`] reads a part at an offset and
does not depend on an earlier read (on Windows it moves the position, so do not mix the two there).

A [`SandboxDir`] opens its own children with `open_dir` and `open_file`. A child name is one plain name: it is
checked and denied before anything is opened, and a child on another mounted file system is not opened.

A child name that starts with `~` is a plain name here: a [`SandboxDir`] child is never expanded, so `~notes` is
the file `~notes`. Only a path the model writes whole is refused as `Tilde`, and a listing prints such a child at
the top of an anchor-relative listing as `./~name`, so the printed path can be passed back unchanged. A child
name with a colon is refused as `Colon` on every platform, so a listing never shows a name that Windows cannot
hold.

# Common refusals

Every refusal reads `<input>: refused, <reason>. <next step>.` where `<input>` is the model's own text, escaped
and capped, or `the path` when the input is not safe to echo. The table gives the reason and next step, the text
after `<input>: refused, `. Seven kinds say what happened and have no `refused,`: `NotFound`, `Changed`,
`AlreadyExists`, `RootChanged`, `NotEmpty`, `ReplacedByOther` and `Stopped` read `<input>: <text>`. For a move, the echoed input has
its side in front of it: `from "<input>": ` for the source and `to "<input>": ` for the destination, built from
the model's own text only. Show every text to the model
unchanged: it never holds an allowed folder, the home dir, a protected dir or a canonical path.
Match on [`SandboxErrorKind`] to decide, never on the text.

| Kind | Text |
|---|---|
| `Empty` | `the path is empty. Give a file or folder path.` |
| `TooLong`, `ComponentTooLong`, `TooManyComponents` | `the path is too long (max 4096 bytes, 255 per name, 64 parts). Use a shorter path.` |
| `ControlCharacter` | `the path contains a control or invisible character. Retype it without them.` |
| `Tilde` | `"~" is not expanded. Use an absolute path or one relative to the working directory. For a file whose name starts with "~", write "./~name".` |
| `ParentComponent` | `".." is not allowed. For a file outside the working directory give its absolute path; the user will be asked.` |
| `Backslash` | `"\" is not a separator here. Use "/".` |
| `DriveRelative`, `RootRelative` | `give a full path with a drive ("C:\…") or a relative one.` |
| `UncPath`, `DevicePath` | `network and device paths are not allowed. Use a local path.` |
| `Colon` | `this is not a valid Windows file name (colon). Use a plain name.` |
| `InvalidCharacter` | `this is not a valid Windows file name (invalid character). Use a plain name.` |
| `ReservedName` | `this is not a valid Windows file name (reserved device name). Use a plain name.` |
| `ReservedName`, for a write | `a write cannot use a temporary file name (".<name>.<16 hex digits>.tmp"), which listings hide. Use another name.` |
| `TrailingDotOrSpace` | `this is not a valid Windows file name (trailing dot or space). Use a plain name.` |
| `ShortName` | `short "~1" names are not accepted. Ask the user to rename it.` |
| `NotAllowed` | `it is not in an allowed folder. Ask the user to allow it; do not try other paths to the same file.` |
| `ReadOnly` | `the folder is read-only for you. Ask the user for write access, or tell them the change.` |
| `Denied(Secret)` | `secret files are never readable or writable. Do not retry with another spelling; ask the user for the value you need.` |
| `Denied(AutoRun)` | `writing build, hook or start-up files is not allowed (reading is fine). Tell the user the change; they can apply it.` |
| `Denied(SystemDir)` | `system folders are never accessible. Tell the user what you need.` |
| `Denied(Protected)` | `this app's own settings are never accessible. Tell the user what you need.` |
| `Symlink` | `a part of the path is a symbolic link, and links are not followed. Tell the user, or ask them to place the file inside the allowed folder.` |
| `ReparsePoint` | `a part of the path is a link or cloud placeholder (reparse point) and is not followed. Tell the user it is a cloud or link placeholder and ask them to move it into the folder; do not try other paths.` |
| `Alias` | `the path names a file by another spelling. Use the exact name as listed.` |
| `NotADirectory` | `a part of the path is a file, not a folder. Check the path by listing the folder.` |
| `NotFound` | `it does not exist. Check the name by listing the folder.` |
| `NotRegular` | `it is not a regular file (folder, pipe, socket or device). List a folder to see what it holds; give a file path to read.` |
| `SpecialFilesystem` | `kernel and device file systems are never readable. Tell the user what you need.` |
| `RootChanged` | `it is in an allowed folder that changed on disk since the user allowed it. Ask the user to allow it again.` |
| `MountBoundary` | `it is on another mounted file system, which a listing does not enter. Tell the user.` |
| `NotOwned` | `the file belongs to another user and is not replaced. Write under a new name or tell the user.` |
| `MultipleLinks` | `the file has several hard links and is not replaced. Write under a new name or tell the user.` |
| `TooManyNewDirs` | `it needs more than 8 new folders. Create a shallower path.` |
| `AlreadyExists` | `it already exists. Read it, then replace it or choose another name.` For a move: `it already exists, and a move does not replace it unless overwrite is true (files only).` |
| `Changed` | `it changed since you read it. Read it again, then redo the edit.` |
| `TooLarge` | `the content is over the write limit. Write a smaller file, or tell the user.` |
| `NonUtf8` | `a folder name is not valid UTF-8 and cannot be used. Tell the user the path; it cannot be opened by this tool.` |
| `NotEmpty` | `the folder is not empty, and only empty folders are deleted. List it with list_files. If it holds only a few entries, delete them one by one, then the folder; otherwise tell the user, who can delete it faster.` |
| `Stopped` | `stopped before anything changed, because the call was cancelled or timed out.` |
| `NotReplaced` | `it is a folder or a symbolic link, and overwrite replaces only a file. Choose another destination.` |
| `ReplacedByOther` | `the old file here was replaced, but by something other than the checked file from "the source". The old file cannot be restored. Check both names with list_files and tell the user.` |
| `SamePath` | `it is the same as the source. Give a different destination.` |
| `IntoItself` | `a folder cannot be moved into itself. Choose a destination outside it.` |
| `CrossDevice` | `the source and the destination are on different file systems, and a move cannot cross them. For a small text file, read it, write it under the new name, check it, then delete the old one. Otherwise tell the user.` |
| `ContainsProtected` | `it is or holds an allowed folder, the working folder, your home folder or this app's own settings, which are never moved or deleted. Tell the user what you need.` |
| `HoldsDenied(_)` | `the folder holds secret, build, start-up or app settings files whose protection the move would change. Tell the user; they can move it.` |
| `TreeTooLarge` | `the folder holds more than 10000 entries in its top levels to check before a move. Move smaller folders, or tell the user.` |
| `Internal` | `the sandbox was not built correctly (an internal check failed). Tell the user.` |
| `Io` | `could not <op> it (<kind>). Tell the user if it keeps happening.` |

A delete or a move words some kinds differently. Their texts are:

| Kind, for a delete or a move | Text |
|---|---|
| `Denied(AutoRun)` | `deleting or moving build, hook or start-up files is not allowed (reading is fine). Tell the user; they can do it.` |
| `NotOwned` | `it belongs to another user and is not deleted or moved. Tell the user.` |
| `NotRegular` | `it is a pipe, socket or device, which is not deleted or moved. Tell the user.` |
| `ReservedName`, a temporary name | `a temporary file name (".<name>.<16 hex digits>.tmp") belongs to this app and is not deleted or moved. Use another name.` |
| `ReservedName`, a resource fork | `"..namedfork" names a macOS resource fork, which is not deleted or moved. Use the file's own path.` |
| `Changed`, for a move only | `it changed while it was being moved. Check it and try again.` |

`<op>` is `read`, `open`, `list`, `write`, `create folder`, `delete` or `move`, and `<kind>` is the
`std::io::ErrorKind` text, for example `permission denied`. The operating system's own message is dropped from
`Display`.
[`SandboxError::class`] says what to do with an error: [`ErrorClass::Retryable`] for the kinds `NotFound`, `Io`,
`Changed`, `AlreadyExists`, `RootChanged`, `NotEmpty`, `NotReplaced` and `Stopped` (the model can act on the text),
and [`ErrorClass::Bug`] for `Internal`. Every other kind, including kinds added later, is an
[`ErrorClass::Refusal`], so a caller that treats a refusal as final stays safe. [`SandboxError::is_refusal`] is
true exactly for those, and is false for the nine kinds above.

The rule is that an error is retryable only when it depends on state that can change between calls. When the same
call can never succeed unchanged, even if a different request would, it is a refusal and its text keeps
`refused,`: a path that needs too many new folders, or a write over the size limit.

# Setup errors

A mistake in how the app sets the sandbox up is not a [`SandboxError`]. [`SandboxBuilder::build`],
[`Sandbox::for_dir`], [`Sandbox::with_entry`] and [`CanonicalDir::new`] return a [`SandboxBuildError`], whose
[`SandboxBuildErrorKind`] says what is wrong (a `protect` path that is not absolute, has a `..` or is a root, no
`protect` or `no_protected_dirs`, too many entries, an entry in a denied place, a folder that cannot be opened) and
whose `Display` names the path the app gave. It is for the developer: log it, and never show it to the model. A
[`SandboxError`] never holds a path of the app, not even in `Debug`.

# Listings

[`SandboxDir::entries`] returns at most `limit` entries. `truncated` is set when names were left out, by `limit` or
by the read cap [`MAX_DIR_NAMES`]. Below the cap the names are in bytewise order; above it the kept names are an
arbitrary subset. Each entry says what it is without following a link, and:

- A denied name is still listed, with `denied()` set. Hide it or mark it: the model is better off not being
  pointed at a name that every call will refuse.
- A name that is not valid UTF-8 has `name()` of `None`, and an escaped, lossy `display()`.
- `other_mount()` is set for a name on another mounted file system. Opening it as a child gives `MountBoundary`.
- `is_temp()` is set for the temp names of a write. Hide those too.
- A name that is removed while the listing is made is left out. Any other error on one name (permission, an I/O
  error) keeps the name, as `EntryKind::Other` with size 0 and `unreadable()` set, so one bad name never fails the
  listing. An error of the folder itself still fails it with `Io`.
- `offer_to_model()` answers "should a tool show this name": it is `false` for a denied name, a temp name, a
  symlink and a name that is not UTF-8, and `true` for the rest, including `other_mount()` and `unreadable()`
  names, which the tool can mark. Prefer it to your own filter.

# Writing

A write goes to a temp file next to the target (`.<name>.<16 hex digits>.tmp`), is synced, and is then committed.
A new file is committed with a rename that cannot replace a file it did not see. An overwrite is checked against
`Expect` just before a plain rename, so a write by another process in that gap is replaced without notice.
[`is_temp_name`] and `DirEntry::is_temp` find the temp names, so a listing can hide them.

- **Temp-style names.** A write path may not name a temp-style file or folder (`.<name>.<16 hex digits>.tmp`). It
  is refused as `ReservedName`, so a listing never hides a file that the model made.
- **Modes.** A new file is never executable. An overwrite keeps the old file's mode, minus setuid and setgid, so
  replacing the contents of an executable script leaves it executable. "Never executable" holds on unix only:
  Windows has no exec bit.
- **Umask.** New folders are made `0o777` and new files `0o666`, both reduced by the process umask. Under a umask
  of `0` they are world-writable. Set a sane umask in the app.
- **Existing targets.** A target that belongs to another user, or has several hard links, is not replaced
  (`NotOwned`, `MultipleLinks`). A file without the owner write bit (a read-only file, mode `0o444` for example)
  is not replaced either: the write gives `Io` with `permission denied`, as a write to it would, and the file is
  left as it was. On Windows a rename onto a file with the READONLY attribute may fail with an access error
  (which reaches the caller as `Io`) or may not.
- **Size.** A write of more than [`MAX_WRITE_BYTES`] (16 MiB) is refused as `TooLarge` before any folder or temp
  file is made. [`WriteOptions::with_max_bytes`] sets another limit for one call.
- **Durability.** [`WriteReport::durable`] says whether the write reached stable storage as far as the platform
  can confirm. The file is in place whatever it says. `false` means that a flush failed after the commit (the
  parent folder could not be synced on unix), so the new content may not survive a crash; it is not an error
  and nothing is rolled back. A volume that cannot sync a folder at all (some network and FUSE file systems)
  gives `durable: true`, because the file's own sync is all there is to confirm. On Windows `durable` means the
  file's own `sync_all` succeeded before the rename; there is no parent sync. Do not retry a write because
  `durable` is `false`: the file is already there, and a retry with `Expect::Absent` gives `AlreadyExists`.
- **New folders.** Each folder that `with_create_dirs` makes is synced in its parent, so a crash after the commit
  cannot lose the folder that holds the file. A folder that the user may search but not read (mode `0o300`) is
  not synced and is not an error. On macOS a folder that the user may write and search but not read cannot be
  walked at all, so a write below it gives `Io` (permission denied) before any folder is made.
- **Leftovers.** A crash leaves a temp file. A failed write can leave the folders that `with_create_dirs` made.
  When the file is committed with a hard link and the temp name cannot be removed, the write still succeeds and
  the temp name stays as a second name for the file.
- **No atomic create on FAT and exFAT.** These file systems have neither a no-replace rename nor hard links, so
  the last fallback looks for the target and then renames. A file created by someone else in those few
  system calls can be replaced while the write reports `Created`. Every other file system decides in the kernel.
- **The replace** drops the old file's extended attributes and ACLs. On unix it keeps the old file's group when the
  process may set it; a user who is not a member of that group gets the group the file was made with, and the
  group bits are cleared, so the replacement never gives a group more access than the old file did. On Windows
  the replacement is a new file that carries the ACL of its folder, not the old file's ACL.

# Platforms

- **Linux** resolves a path with `openat2` where it exists and walks the path with `openat` otherwise. If `/proc`
  is not mounted, the check of the real path after the open is skipped, and with it the second deny check after a
  `create_dirs` write. The walk is still the authority.
- **macOS** has no `openat2`, so it always walks. A folder in the path with mode `0711` gives `Io` with
  `permission denied`, because the walk needs to read it. `/tmp` and `/var` are links into `/private`: give
  [`CanonicalDir::new`] the real path, which it makes for you.
- **Windows is best-effort.** There is no fd-relative open, so each part of the path is checked, then the file is
  opened, then its real path is compared with what was asked. A window remains between the check and the open,
  and the final rename resolves its paths again: a junction swapped in after the check can send the committed
  file outside the entry. That needs a second, hostile local process; the model has no tool that makes links.
  For a delete and a move the same holds (see Delete and move): `remove_file`, `remove_dir`, `hard_link` and
  `rename` resolve their paths again, so a junction swapped into a parent after the check can redirect the
  operation outside the entry; a file that appears at the destination between the look and `rename` is replaced;
  and the scan of a folder move and the rename are not atomic. Each needs a hostile local process.
- **Windows has no system-folder rule.** The fixed `SystemDir` deny covers the kernel and device folders of Linux
  and macOS (`/proc`, `/sys`, `/dev`, `/net` and the like). On Windows only the device names are refused (by
  shape), so `C:\Windows` is as open as any other folder that an entry covers. Do not make it an entry, and
  `protect` it if an entry could reach it.
- **OneDrive and other cloud placeholders are refused on purpose.** Any reparse point that is not a symlink or a
  junction (a cloud placeholder, a deduplicated file) gives `ReparsePoint`. Documents and Desktop often sit under
  OneDrive. The message tells the model to ask the user to move the file into the folder.
- **8.3 short names** (`CREDEN~1.JSO`) are refused on every platform as `ShortName`, because a FAT, exFAT or
  NTFS mount on Linux or macOS can answer to them.
- **The deny set is a second line, not a guarantee.** The `build.rs` and `Makefile` rules cannot stop
  `Cargo.toml` pointing `build = "x.rs"` at any file. Do not run what the model wrote without a person looking.

# Delete and move

[`Sandbox::remove`] and [`Sandbox::rename`] change the names in a folder, not the content of a file. Both take
the options struct that carries the stop flag ([`RemoveOptions::with_stop`], [`RenameOptions::with_stop`]); the
flag is read once more right before the commit, and a call without one cannot be cancelled.

- **What goes.** A delete takes a file, a link (the link only, never what it points to) or an empty folder; a
  folder with anything in it is `NotEmpty`, decided by the kernel when the call runs. There is no trash.
- **Names, not paths.** Both resolve the parent of each name the way [`Sandbox::check`] does and act on that parent,
  so the final name is never followed. On unix the work uses `unlinkat` and `renameat` on pinned parents. A
  swapped link is deleted or moved as the link it is, and the target is untouched.
- **A move never replaces what it did not see.** The destination must be missing, committed with a rename that
  cannot replace (`renameat2` with `RENAME_NOREPLACE`, `renamex_np` with `RENAME_EXCL`). With
  [`RenameOptions::with_overwrite`] a **file** may replace a file that was checked just before (a link, a folder or
  a file with several hard links is never replaced). A folder or a link is always moved without replacing. On a
  volume without a no-replace rename, a look and then a plain rename is used, and a name created in that gap is
  replaced.
- **Hard links.** One name of a file with several is deleted or moved; the other names keep the content, and the
  report carries the link count (`None` on Windows, where it is not read).
- **Folders.** A folder move is refused when it would hold itself (`IntoItself`), cross a device (`CrossDevice`),
  or contain an entry, the working folder, home or a guarded folder (`ContainsProtected`). Its subtree is walked
  to a depth that is worked out per move (at least the longest multi-component deny rule, and deeper where a
  protected folder is deeper) and the deny verdicts of every path are compared before and after the move. A move
  that would remove a secret's protecting parent (`~/.config` to `~/cfg`) or plant an auto-run or protected path
  (`x` to `~/.config`) is `HoldsDenied`. A whole repository still moves, because its hooks are denied under both
  names. The walk reads at most [`MAX_MOVE_TREE_ENTRIES`] (10,000) entries, or what
  [`RenameOptions::with_max_tree_entries`] sets (`TreeTooLarge`), refuses another mount or a
  name that is not UTF-8 inside the depth, and never follows a link. Below the depth, mounts and names are not
  looked at, because they cannot change a verdict.
- **When a rename can change the inode.** On file systems where a rename can change the inode (overlayfs without
  xino, some FUSE file systems, FAT), a move can fail with `Changed` and is put back. Nothing is lost.
- **A swap after the commit.** On the unix route that replaces a file, a swap or an identity miss found after the
  commit is reported truthfully, and the old file is not restored.
- **Case-only renames** (`a.txt` to `A.txt`) use a plain rename on a case-insensitive volume.
- **Granted folders are guarded.** [`Sandbox::with_guarded`] adds folders that a standing grant covers: moving or
  deleting one, or a folder above it, is `ContainsProtected`, so two moves cannot re-point a grant at new content.

**Windows is best-effort.** A file is moved by hard link and then remove, with a check that the new name is the
file that was seen; where the volume has no hard links, by a look and a rename. Any reparse point that is not a link
or a junction (a cloud placeholder, a deduplicated file) is refused as `ReparsePoint`, also when it sits inside a
folder that is moved. A file with the READONLY attribute is neither deleted nor replaced. When the old name of a
moved file cannot be removed (a file open in an editor), the file has both names, the report says so, and a later
write through either name changes both. Three windows remain, and each needs a second, hostile local process:

- `remove_file`, `remove_dir`, `hard_link` and `rename` resolve their paths again, so a junction swapped into a
  parent after the check can redirect the operation outside the entry;
- a file that appears at the destination between the look and the rename is replaced;
- the scan of a folder and the rename are not atomic.

**What the sandbox does not close** for these two calls:

- A local process can replace the final name between the look and the commit. The object is still a name in the
  same pinned parent inside the entry, and the overwrite check narrows that case to a few system calls. The kind
  that a person approved is not checked again for a "once" answer, so after such a swap a deleted link may have
  become a deleted file.
- The scan and the rename are not atomic. The model cannot add a file in between, because its calls do not run
  together, and a call that timed out or was cancelled stops at its next check and never commits after it. A caller
  without a stop flag does not get this.
- Volumes without a no-replace rename (folders and links) can replace a destination created in the gap. A folder move there can also replace an empty destination folder.
- Deleting one name of a hard-linked file leaves the content under the other names.
- There is no trash: a delete is final, and version control is the user's recovery.
- A broad write grant covers deletes and moves in its folder, and inside a read+write entry they are never asked.
  A move's "this turn" answer never covers a delete.
- A grant for a folder that has moved dangles by path until it expires; it never covers the new place.
- Folders made by `create_dirs` stay after a later failure, `CrossDevice` included.
- A relative link that is moved resolves differently for other programs. The sandbox never follows it, and the
  model cannot make one.
- On a case-insensitive Linux volume an entry still matches by exact name. The deny rules and the folder checks
  fold case, so the gap fails closed for guarded paths.
- The check of the real path after the open is skipped where `/proc` is not mounted (and on other unix). The walk
  still holds the path inside the entry, and the checks by name have run.

# Threat model

The model is untrusted and can write any path string. It cannot make links, mounts or other processes. The
sandbox is not a boundary against a hostile local process.

| Threat | What stops it |
|---|---|
| `..`, `~`, drive, UNC and device forms, control and invisible characters | refused by shape and syntax, with no I/O |
| a link in the path, below an entry | refused: `Symlink` (and `ReparsePoint` on Windows). On unix it is never followed; Windows is best-effort, see Platforms |
| a link in the path of a file outside every entry | the canonical form is checked, then a person is asked |
| secrets, build and start-up files, system and kernel folders, the app's own folders | a fixed deny set that an app can only add to with `protect`; `build` makes the app say it chose |
| a folder swapped for a link between check and open | the path is held on fds and walked with no link followed (unix) |
| a changed file between read and write | `Expect::Unchanged` with the stamp of the read |
| a fifo, socket, device or special file system | `NotRegular`, `SpecialFilesystem` |
| an automount reached through `/net`, `/misc`, `/afs`, `/Network` | the fixed roots are denied by name |
| a delete or move of a protected folder or of a folder above one, or of an entry, the working folder or home | `ContainsProtected`, with case folded; an empty rest is the same |
| a move that strips a secret's protecting parent, or plants an auto-run or protected path | the deny verdicts of the moved tree are compared before and after: `HoldsDenied` |
| a final name swapped for a link before the delete or move | the final name is never followed: the link itself goes, and the target is untouched |
| a move that replaces what it did not see | the destination must be missing (a rename that cannot replace); an overwrite is restamped and only replaces a file |
| a call that commits after its timeout or cancel | the stop flag is read in the scan and right before the commit |

What the sandbox does not close:

- Hard links that existed before are readable.
- A [`SandboxDir`] that is held keeps working in a folder that an outside process renames away mid-call.
- The Windows windows above, and a Windows identity that is a creation time, which any writer can set.
- The identity of an entry can repeat after it is deleted and recreated (inode reuse).
- `Expect::Unchanged` compares times and size. On a file system with coarse or no change time, a change inside
  one tick can be missed. On Windows, an overwrite that this sandbox makes moves the last-write time at least
  1 ms past the file it replaces, so two writes through the sandbox are told apart even in one tick. That is best
  effort: the step is taken on the temp file before the rename and a refusal is ignored, so it never fails a
  write, and a file system that rounds the time, such as FAT, can still miss it. A file that is dated in the
  future passes that date on: its replacement is dated 1 ms later, not at the clock. An outside writer that keeps the
  size, lands in the same tick as the read and keeps the creation time (NTFS file-name tunneling) is not seen.
- A bind mount of a protected folder, and any alias of one that the sandbox does not resolve, are not matched.
  Using such a path still needs a person's approval. On macOS the `/System/Volumes` tree, where the data volume
  is mounted a second time, is a `SystemDir` by itself.
- `check` can trigger an automount outside the fixed roots, for example a site autofs or `x-systemd.automount`
  mount, or a link into `/net/host`. That needs a link or mount that the model cannot make. Run `check` through
  `spawn_blocking` and bound the number of file calls at once.
- For a path in no entry, `Err(NonUtf8)` tells the model that the canonical form is not UTF-8, and `Denied`
  tells it that a link points into a denied folder. Both are one bit, and the model sees no name.
- A write that fails after `create_dirs` made folders does not remove them.
- An overwrite is checked against `Expect` just before a plain rename, so a write by another process in that gap
  is replaced without notice. Only a new file is committed with a rename that cannot replace a file it did not see.

# Handing off to the tool layer

1. **`check` blocks.** Call it through `tokio::task::spawn_blocking` on a cloned [`Sandbox`], never on the
   runtime thread.
2. **Bound the file calls.** A hung network or FUSE file system pins a blocking-pool thread, so limit the number
   of calls in flight, for example with a semaphore of 4.
3. **Tell the model its working directory.** Use `sandbox.anchor().display()` in the system prompt: "Your working
   directory is `<anchor>`. Paths may be relative to it or absolute. `~`, `..` and symbolic links are refused.
   Reads and writes outside the allowed folders ask the user. Some files (secrets, build and start-up files,
   this app's settings) are always refused: tell the user instead of trying another path."
4. **Binary files and lossy UTF-8** belong to the read tool. The sandbox returns bytes.
5. **Hide temp names** in listings with `DirEntry::is_temp` or [`is_temp_name`].
6. **A wildcard arm on [`Standing`] and on [`SandboxErrorKind`] must map to Ask or Deny,** never to Allow.
7. **Show a `SandboxError` as it is.** Do not add a list of the allowed folders. `Display` drops the operating
   system's message, but `source()` still returns it, and the `Debug` form of [`Sandbox`], [`Checked`], [`Grant`],
   [`CanonicalDir`], [`SandboxFile`] and [`SandboxDir`] holds real paths. Log those if you must, and never send
   them, or the error chain, to the model.
8. **The prompt names the scope.** For "once" show [`Checked::display`] and [`Checked::created_dirs`]. For
   "always" show [`Checked::dir`] "and everything under it", and offer it only when [`Checked::grant_dir`] is
   `Some`. For `NeedsWrite`, also show the folder of [`Checked::entry`] (`entry().map(AllowedEntry::dir)`) next to
   the display: with two entries, the display alone does not say which folder is asking for write access. A
   [`SandboxFile`] or [`SandboxDir`] shows its folder as `base().display()`.
9. **A grant belongs to the sandbox that minted it,** and to its clones and derived sandboxes. `with_grant` with
   the grant of a different sandbox is a `SandboxBuildError` (`ForeignGrant`). An equal grant is kept once, and a
   sandbox holds at most [`MAX_GRANTS`]. Attach grants per call to a grant-free base sandbox, and never store a
   sandbox that holds a grant: the grant then outlives the call that the person answered. If you do keep them,
   call [`Sandbox::without_grants`] at the end of the turn. [`Sandbox::without_entry`] also drops the grants at or
   under the folder it removes.
10. **A "once" grant opens through the folder that was pinned when it was made.** If that folder was replaced
    since, the call fails with `RootChanged`. A write that fails its second deny check after `create_dirs` leaves
    the folders it made.
11. **Only a [`SandboxDir`] stops at a mount.** `open_file` and `write_file` by path can cross one; the children of
    a [`SandboxDir`] cannot, and give `MountBoundary`.
12. **Check with the strongest access the whole call needs.** An edit that reads and then writes checks with
    `ReadWrite`, so the person is asked once. A `Read` check followed by a write asks twice, or fails with
    `ReadOnly` in the tool.
13. **Cancelling a write.** A `spawn_blocking` closure cannot be stopped. Never report "cancelled" to the model once
    a write closure has started: the write may still complete, so say that the outcome is unknown. Hold the
    concurrency permit (item 2) inside the closure, so a cancelled caller does not free it while the write still
    runs.
14. **Keep the stamp with its content.** Take [`FileStamp`] from the same [`SandboxFile`] that supplied the
    content, and pass it to `Expect::Unchanged`. Treat `Changed` as "re-read": read the file again and redo the
    edit. `Expect::Unchanged` cannot see a rewrite in the same tick at the same size (see the threat model).
15. **Persist "always" as data.** An "always" answer is an entry: store `dir().path()` and `access()` as text
    (`Access::as_str` gives `read` or `read_write`), and on load call [`CanonicalDir::new`] on the path, map the
    text back with `str::parse::<Access>()` (it accepts exactly those two names; an error is "forget it"), and call `with_entry` with
    `AllowedEntry::new(dir, access)`. Treat a [`SandboxBuildError`] on load (the folder is gone, or is now
    denied, or its path is not UTF-8 and so is not an entry to keep) as "forget this entry", and log it. Do not store a [`Grant`]: it is valid for one sandbox only.
16. **Retry by class.** [`SandboxError::class`] tells a retry loop what to do: `Retryable` kinds can be shown to
    the model so it tries again; a `Refusal` is final for that request; a `Bug` goes to the developer. Show the
    text to the model in every case.
17. **Judge a seeded folder without opening it.** [`Sandbox::path_always_eligible`] gives the answer of
    [`Sandbox::always_eligible`] for a canonical absolute **path**, from its text alone and with no system call.
    A relative path, a path that is not UTF-8, and a path with a `.` or `..` component are never eligible. Pass
    the canonical form: a link is judged as written.
18. **Protect a folder after build.** [`Sandbox::with_protected`] returns a derived sandbox with one more protected
    folder (the session store's, for example) by the rule of `SandboxBuilder::protect`; this sandbox is
    unchanged, and the same folder twice adds nothing. Reading, writing and listing under it are then denied.
19. **Tell the person about hard links.** A read of a file with more than one hard link is allowed, because
    package stores use them. [`SandboxFile::link_count`] gives the count (`None` on Windows) so the app can show a
    note; it is not an error, and the model is not told.
20. **`~/bin` and `.local/bin`.** A write under the `bin` folder of home, or under `.local/bin`, is denied as
    `AutoRun`, because a file there runs when the user types its name. They are never offered as "always".

# What an app cannot do

The types that carry a decision cannot be forged from outside the crate: their fields are private, and the
result types and every enum are `#[non_exhaustive]`. These examples are compiled with the page, so a change that
opens one of them fails the build. The first example is the control: every name used below resolves.

```
# use llm_discovery_agent_core::fs_sandbox::{
#     Access, AllowedEntry, CanonicalDir, CappedRead, Checked, DenyKind, DirEntry, EntryKind, ErrorClass,
#     Expect, FileStamp, Grant, GrantScope, Listing, Sandbox, SandboxBuildError, SandboxBuildErrorKind,
#     SandboxBuilder, SandboxDir, SandboxError,
#     SandboxErrorKind, SandboxFile, Standing, WriteOptions, WriteOutcome, WriteReport,
# };
# fn names(_: (Access, AllowedEntry, CanonicalDir, CappedRead, Checked, DenyKind, DirEntry, EntryKind)) {}
# fn more(_: (Expect, FileStamp, Grant, GrantScope, Listing, Sandbox, SandboxBuilder, SandboxDir)) {}
# fn rest(_: (SandboxError, SandboxErrorKind, SandboxFile, Standing, WriteOptions, WriteOutcome, WriteReport)) {}
# fn class(_: (ErrorClass, SandboxBuildError, SandboxBuildErrorKind)) {}
fn kind(standing: Standing) -> &'static str {
    match standing {
        Standing::Allowed => "allow",
        // A wildcard arm is required, and it must be Ask or Deny.
        _ => "ask",
    }
}
```

A result type cannot be built with a struct literal:

```compile_fail,E0639
# use llm_discovery_agent_core::fs_sandbox::{CanonicalDir, WriteOutcome, WriteReport};
# fn forge(base: CanonicalDir) {
let _ = WriteReport {
    outcome: WriteOutcome::Created,
    size: 0,
    created_dirs: 0,
    base,
    relative_display: String::new(),
};
# }
```

```compile_fail,E0639
# use llm_discovery_agent_core::fs_sandbox::CappedRead;
# fn forge() {
let _ = CappedRead { bytes: Vec::new(), truncated: false };
# }
```

```compile_fail,E0639
# use llm_discovery_agent_core::fs_sandbox::Listing;
# fn forge() {
let _ = Listing { entries: Vec::new(), truncated: false };
# }
```

A decision cannot be read or changed through a field:

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::Checked;
# fn peek(checked: &Checked) {
let _ = &checked.need;
# }
```

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::Grant;
# fn peek(grant: &Grant) {
let _ = &grant.scope;
# }
```

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::SandboxFile;
# fn peek(file: &SandboxFile) {
let _ = &file.file;
# }
```

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::SandboxDir;
# fn peek(dir: &SandboxDir) {
let _ = &dir.handle;
# }
```

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::CanonicalDir;
# fn peek(dir: &CanonicalDir) {
let _ = &dir.open;
# }
```

```compile_fail,E0616
# use llm_discovery_agent_core::fs_sandbox::SandboxError;
# fn peek(error: &SandboxError) {
let _ = &error.kind;
# }
```

The permit that the tool side needs is not nameable:

```compile_fail,E0432
use llm_discovery_agent_core::fs_sandbox::Rest;
```

Every public enum needs a wildcard arm. Listing all of the variants is not enough:

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::Standing;
# fn f(s: Standing) {
match s {
    Standing::Allowed | Standing::NeedsWrite | Standing::Outside => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::DenyKind;
# fn f(k: DenyKind) {
match k {
    DenyKind::SystemDir | DenyKind::Protected | DenyKind::Secret | DenyKind::AutoRun => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::GrantScope;
# fn f(s: GrantScope) {
match s {
    GrantScope::Target | GrantScope::Dir => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::EntryKind;
# fn f(k: EntryKind) {
match k {
    EntryKind::File | EntryKind::Dir | EntryKind::Symlink | EntryKind::Other => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::Expect;
# fn f(e: Expect) {
match e {
    Expect::Any | Expect::Absent | Expect::Unchanged(_) => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::WriteOutcome;
# fn f(o: WriteOutcome) {
match o {
    WriteOutcome::Created | WriteOutcome::Overwrote { .. } => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::ErrorClass;
# fn f(c: ErrorClass) {
match c {
    ErrorClass::Refusal | ErrorClass::Retryable | ErrorClass::Bug => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::SandboxBuildErrorKind as B;
# fn f(k: B) {
match k {
    B::NotAbsolute | B::ParentComponent | B::ProtectRoot | B::ProtectUnresolvable | B::ProtectionUnset
    | B::TooManyEntries | B::EntryDenied(_) | B::EntryReplaced | B::ForeignGrant | B::TooManyGrants
    | B::NonUtf8 | B::NotADirectory | B::Io => {}
}
# }
```

```compile_fail,E0004
# use llm_discovery_agent_core::fs_sandbox::{DenyKind, SandboxErrorKind as K};
# fn f(kind: K) {
match kind {
    K::Empty | K::TooLong | K::ComponentTooLong | K::TooManyComponents | K::ControlCharacter | K::Tilde
    | K::ParentComponent | K::Backslash | K::DriveRelative | K::RootRelative | K::UncPath | K::DevicePath
    | K::Colon | K::ReservedName | K::TrailingDotOrSpace | K::InvalidCharacter | K::ShortName
    | K::NotAllowed | K::ReadOnly | K::Denied(_) | K::Symlink | K::ReparsePoint | K::Alias
    | K::NotADirectory | K::NotFound | K::NotRegular | K::SpecialFilesystem | K::RootChanged
    | K::MountBoundary | K::NotOwned | K::MultipleLinks | K::TooManyNewDirs | K::AlreadyExists
    | K::Changed | K::TooLarge | K::NonUtf8
    | K::NotEmpty | K::NotReplaced | K::ReplacedByOther | K::SamePath | K::IntoItself | K::CrossDevice | K::ContainsProtected
    | K::HoldsDenied(_) | K::TreeTooLarge | K::Stopped
    | K::Internal | K::Io => {}
}
# }
```
