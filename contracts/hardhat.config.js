require("@nomicfoundation/hardhat-toolbox");

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: {
    version: "0.8.28",
    settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "cancun" },
  },
  networks: {
    // The in-process chain behind `npx hardhat node`: 50 funded dev accounts, enough for
    // admin + coordinator + verifier + up to 47 trainers (the default 20 allows only 17).
    hardhat: { accounts: { count: 50 } },
    // `npx hardhat node` starts this chain on http://127.0.0.1:8545
    localhost: { url: "http://127.0.0.1:8545" },
    // Private Besu network (QBFT, zero gas price). Key comes from the environment.
    besu: {
      url: process.env.BESU_RPC_URL || "http://127.0.0.1:8545",
      chainId: 20261127,
      gasPrice: 0,
      accounts: process.env.DEPLOYER_KEY ? [process.env.DEPLOYER_KEY] : [],
    },
  },
};
