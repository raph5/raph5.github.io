#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# build
npm run build
make -C server

# deploy
scp server/personal-website site-perso:~/personal-website.new
ssh -t site-perso 'mv ~/personal-website.new ~/personal-website && sudo systemctl restart personal-website'
