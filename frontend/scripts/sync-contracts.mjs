// Copies the ABIs and the latest deployment written by the Python side
// (flchain/ledger/abi/) into public/, where the dashboard loads them.
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const src = join(here, "..", "..", "flchain", "ledger", "abi");
const dst = join(here, "..", "public", "contracts");
mkdirSync(dst, { recursive: true });
for (const f of ["ParticipantRegistry.json", "TrainingLedger.json", "deployment.json"]) {
  if (existsSync(join(src, f))) {
    copyFileSync(join(src, f), join(dst, f));
    console.log("synced", f);
  } else {
    console.warn(`missing ${f} (run a federation or 'python -m flchain.ledger.deploy' first)`);
  }
}
