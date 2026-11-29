# Private Besu network (QBFT)

Four Hyperledger Besu validators running QBFT, a Byzantine-fault-tolerant
proof-of-authority consensus: blocks are final immediately, the network
keeps going with one faulty validator (n = 3f + 1), and gas is free
(`zeroBaseFee`, `--min-gas-price=0`), so no real money is involved.

**Status: written but not yet run.** The scripts follow the Besu QBFT
tutorial; expect to adjust small things the first time.

## Start
```
cd deploy/besu
./setup.sh                 # genesis + 4 validator keys (Docker, once)
docker compose up -d       # 4 nodes; RPC on http://127.0.0.1:8545
./check.sh                 # block number grows, 3 peers, 4 validators
```

## Run the federation on it
```
python run.py --deployment configs/deployment/besu.yaml --rounds 3
```
`besu.yaml` sets `poa: true` (QBFT block headers) and `gas_price: 0`, and
deploys fresh contracts on start. The prefunded accounts in the genesis
are the Hardhat development accounts: **for this local network only**.

Contract tests against Besu (optional):
```
cd contracts
DEPLOYER_KEY=0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80 npx hardhat test --network besu
```
(Hardhat's first dev key; never use it on a public network.)

## Stop / reset
```
docker compose down        # stop
docker compose down -v && rm -rf config networkFiles .env   # wipe the chain
```

## Notes
- `prevrandao` is constant on QBFT: the contracts must never use it as randomness (they do not).
- Block period is 2 s, so each transaction waits up to 2 s; a round makes
  about 2n + 4 transactions, so the overhead study should compare Hardhat
  (instant blocks) with Besu (real block time).
- All four validators run on one machine here; on a real deployment, each
  organisation would run its own validator.
