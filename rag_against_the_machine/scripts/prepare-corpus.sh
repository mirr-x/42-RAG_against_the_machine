#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 5 ]]; then
	echo "Usage: $0 <archive> <corpus-dir> <extract-dir> <code-subdir> <docs-subdir>" >&2
	exit 2
fi

archive=$1
corpus_dir=$2
extract_dir=$3
code_subdir=$4
docs_subdir=$5

code_dir="$corpus_dir/$code_subdir"
docs_dir="$corpus_dir/$docs_subdir"

if [[ ! -f "$archive" ]]; then
	if [[ -d "$code_dir" && -d "$docs_dir" ]]; then
		echo "Corpus has already been prepared."
		exit 0
	fi
	echo "Corpus codebase is missing; provide $archive." >&2
	exit 1
fi

corpus_parent=$(dirname "$corpus_dir")
corpus_name=$(basename "$corpus_dir")
mkdir -p "$extract_dir" "$corpus_parent"
staging_dir=$(mktemp -d "$corpus_parent/.${corpus_name}.staging.XXXXXX")
replacement_started=0

cleanup() {
	if [[ "$replacement_started" -eq 0 && -d "$staging_dir" ]]; then
		rm -rf "$staging_dir"
	fi
}
trap cleanup EXIT

unzip -oq "$archive" -d "$staging_dir"
staged_corpus_dir="$staging_dir/$corpus_name"

if [[ ! -d "$staged_corpus_dir/$code_subdir" || ! -d "$staged_corpus_dir/$docs_subdir" ]]; then
	echo "Corpus archive did not contain the expected codebase and docs." >&2
	exit 1
fi

replacement_started=1
rm -rf -- "$corpus_dir"
mv "$staged_corpus_dir" "$corpus_dir"
replacement_started=0
echo "Corpus has been prepared."
