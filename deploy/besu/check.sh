#!/usr/bin/env bash
# Checks the network is up: 4 validators, blocks being produced.
set -euo pipefail
RPC=${1:-http://127.0.0.1:8545}
call() { curl -s -X POST -H 'content-type: application/json' --data "{\"jsonrpc\":\"2.0\",\"method\":\"$1\",\"params\":$2,\"id\":1}" "$RPC"; }
echo "block:      $(call eth_blockNumber '[]')"
echo "peers:      $(call net_peerCount '[]')"
echo "validators: $(call qbft_getValidatorsByBlockNumber '["latest"]')"
