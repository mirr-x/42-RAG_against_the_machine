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

if [[ -d "$code_dir" && -d "$docs_dir" ]]; then
	echo "Corpus codebase is already prepared"
	exit 0
fi

if [[ ! -f "$archive" ]]; then
	echo "Corpus codebase is missing; provide $archive." >&2
	exit 1
fi

mkdir -p "$extract_dir"
unzip -oq "$archive" -d "$extract_dir"

if [[ ! -d "$code_dir" || ! -d "$docs_dir" ]]; then
	echo "Corpus archive did not contain the expected codebase and docs." >&2
	exit 1
fi
