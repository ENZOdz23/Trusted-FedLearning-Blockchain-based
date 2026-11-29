#!/usr/bin/env bash
# Generates the genesis file and the 4 validator keys of a private QBFT network.
# Needs Docker. Run once, from this folder:  ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=${BESU_IMAGE:-hyperledger/besu:24.12.2}

rm -rf networkFiles config && mkdir -p config
docker run --rm -v "$PWD":/work -w /work "$IMAGE" \
  operator generate-blockchain-config --config-file=qbftConfigFile.json --to=networkFiles --private-key-file-name=key

cp networkFiles/genesis.json config/genesis.json
i=1
for dir in networkFiles/keys/*/; do
  mkdir -p "config/node$i"
  cp "$dir/key" "$dir/key.pub" "config/node$i/"
  i=$((i + 1))
done

# node1 is the bootnode: its enode URL is its public key at its fixed IP.
PUB=$(sed 's/^0x//' config/node1/key.pub)
echo "BOOTNODE=enode://${PUB}@172.16.239.11:30303" > .env
echo "Network files written to config/; bootnode: $(cut -c1-40 .env)..."
echo "Start it with:  docker compose up -d"
