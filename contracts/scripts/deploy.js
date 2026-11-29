// Deploys ParticipantRegistry and TrainingLedger, then writes their addresses and ABIs
// to ../flchain/ledger/abi/ so the Python ledger client and the dashboard can find them.
//
//   npx hardhat node                                   # terminal 1: local chain
//   npx hardhat run scripts/deploy.js --network localhost   # terminal 2
const fs = require("fs");
const path = require("path");
const { ethers, network, artifacts } = require("hardhat");

async function main() {
  const [deployer] = await ethers.getSigners();
  const registry = await (await ethers.getContractFactory("ParticipantRegistry")).deploy();
  await registry.waitForDeployment();
  const ledger = await (await ethers.getContractFactory("TrainingLedger")).deploy(await registry.getAddress());
  await ledger.waitForDeployment();

  const chainId = Number((await ethers.provider.getNetwork()).chainId);
  const deployment = {
    network: network.name,
    chainId,
    admin: deployer.address,
    ParticipantRegistry: await registry.getAddress(),
    TrainingLedger: await ledger.getAddress(),
  };

  const outDir = path.join(__dirname, "..", "..", "flchain", "ledger", "abi");
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, "deployment.json"), JSON.stringify(deployment, null, 2));
  for (const name of ["ParticipantRegistry", "TrainingLedger"]) {
    const { abi } = await artifacts.readArtifact(name);
    fs.writeFileSync(path.join(outDir, `${name}.json`), JSON.stringify(abi, null, 2));
  }
  console.log("Deployed:", deployment);
  console.log("ABIs and deployment.json written to", outDir);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
