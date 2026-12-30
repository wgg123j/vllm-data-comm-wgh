#!/usr/bin/env bash
# Run inside a working tree: bash /path/to/setup_git_guard.sh
set -euo pipefail

if [[ $(git rev-parse --is-inside-work-tree 2>/dev/null) != true ]]; then
    echo 'Run this script inside a Git working tree.' >&2
    exit 1
fi
if git config --get core.hooksPath >/dev/null; then
    echo 'Custom core.hooksPath detected. Refusing to modify potentially shared hooks.' >&2
    exit 1
fi
hooks=$(git rev-parse --git-path hooks)
target="$hooks/pre-push"
mkdir -p "$hooks"
tmp=$(mktemp "$hooks/.pre-push.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp" <<'HOOK'
#!/bin/sh
while read -r local_ref local_sha remote_ref remote_sha; do
    case "$remote_ref" in
        refs/heads/main|refs/heads/releases/*)
            echo "Blocked direct push to ${remote_ref#refs/heads/}. Please open a PR." >&2
            exit 1
            ;;
    esac
done
exit 0
HOOK

if [[ -L $target ]]; then
    echo "Refusing to overwrite symlink: $target" >&2
    exit 1
elif [[ -f $target ]] && cmp -s "$tmp" "$target"; then
    chmod +x "$target"
    echo "Already installed: $target"
    exit 0
elif [[ -e $target ]]; then
    echo "Existing hook left intact: $target. Integrate manually." >&2
    exit 1
fi
chmod +x "$tmp"
ln "$tmp" "$target"
echo "Installed $target (all remotes: main, releases/*)"
