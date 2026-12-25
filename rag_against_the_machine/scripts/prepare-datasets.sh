#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 4 ]]; then
	echo "Usage: $0 <archive> <extract-dir> <public-dir> <dataset-dir>" >&2
	exit 2
fi

archive=$1
extract_dir=$2
public_dir=$3
dataset_dir=$4

answered_dir="$dataset_dir/AnsweredQuestions"
unanswered_dir="$dataset_dir/UnansweredQuestions"
mkdir -p "$answered_dir" "$unanswered_dir"

if [[ -f "$answered_dir/dataset_code_public.json" &&
      -f "$answered_dir/dataset_docs_public.json" &&
      -f "$unanswered_dir/dataset_code_public.json" &&
      -f "$unanswered_dir/dataset_docs_public.json" ]]; then
	echo "Datasets have already been prepared."
	exit 0
fi

if [[ ! -f "$archive" ]]; then
	echo "Datasets are incomplete; provide $archive." >&2
	exit 1
fi

mkdir -p "$extract_dir"
unzip -oq "$archive" -d "$extract_dir"

if [[ ! -d "$public_dir/AnsweredQuestions" ||
      ! -d "$public_dir/UnansweredQuestions" ]]; then
	echo "Dataset archive did not contain AnsweredQuestions and UnansweredQuestions." >&2
	exit 1
fi

cp "$public_dir/AnsweredQuestions/"*.json "$answered_dir/"
cp "$public_dir/UnansweredQuestions/"*.json "$unanswered_dir/"
echo "Datasets have been prepared."
