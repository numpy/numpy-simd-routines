#!/bin/sh
# Vendor a DataTables release from npm into doc/_static/datatables: the script
# and the license of datatables.net, the stylesheet of datatables.net-dt.
# Usage: tools/update_datatables.sh [VERSION]   (default: latest)
# Then rebuild the docs with: spin docs -- -E
set -eu

registry=https://registry.npmjs.org
dest=$(cd "$(dirname "$0")/.." && pwd)/doc/_static/datatables
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

version=${1:-latest}
for pkg in datatables.net datatables.net-dt; do
    curl -sSfL "$registry/$pkg/$version" -o "$tmp/meta.json"
    version=$(grep -o '"version":"[^"]*"' "$tmp/meta.json" | head -1 | cut -d'"' -f4)
    integrity=$(grep -o '"integrity":"[^"]*"' "$tmp/meta.json" | head -1 | cut -d'"' -f4)

    curl -sSfL "$registry/$pkg/-/$pkg-$version.tgz" -o "$tmp/pkg.tgz"
    actual=sha512-$(openssl dgst -sha512 -binary "$tmp/pkg.tgz" | openssl base64 -A)
    if [ "$actual" != "$integrity" ]; then
        echo "$pkg: tarball does not match the registry's sha512" >&2
        exit 1
    fi
    mkdir "$tmp/$pkg"
    tar -xzf "$tmp/pkg.tgz" -C "$tmp/$pkg"
done

mkdir -p "$dest"
cp "$tmp/datatables.net/package/js/dataTables.min.js" \
    "$tmp/datatables.net-dt/package/css/dataTables.dataTables.min.css" "$dest/"
cp "$tmp/datatables.net/package/License.txt" "$dest/LICENSE"
echo "DataTables $version -> $dest"
