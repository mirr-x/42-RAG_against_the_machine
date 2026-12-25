#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 5 ]]; then
	echo "Usage: $0 <archive> <download-dir> <moulinette> <fedora> <ubuntu>" >&2
	exit 2
fi

archive=$1
download_dir=$2
moulinette=$3
fedora=$4
ubuntu=$5

if [[ -x "$moulinette" ]]; then
	echo "Moulinette has already been prepared."
	exit 0
fi

if [[ ! -f "$archive" ]]; then
	echo "Moulinette is missing; provide $archive." >&2
	exit 1
fi

mkdir -p "$download_dir"
unzip -oq "$archive" -d "$download_dir"

echo "saved moulinette to $download_dir"

if [[ -f "$fedora" ]]; then
	chmod +x "$fedora"
fi
if [[ -f "$ubuntu" ]]; then
	chmod +x "$ubuntu"
fi

if [[ ! -x "$moulinette" ]]; then
	echo "Moulinette archive did not contain the expected executable." >&2
	exit 1
fi

echo "Moulinette has been prepared."
