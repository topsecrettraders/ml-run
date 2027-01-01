"""python -m mlcore <job>. Writes reports/<job>, also when the job fails.
If reports.pub is here (a public copy of this code) the report is locked so only its owner can read it,
and nothing the job prints is shown."""
import os
import sys
import traceback
from importlib import import_module

SECRETS = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
LOCK = "reports.pub"


def clean(text):
    """No secret ever reaches a report or a log."""
    for name in SECRETS:
        value = os.environ.get(name, "").strip()
        if len(value) > 3:
            text = text.replace(value, "***")
    return text


def main():
    job = sys.argv[1].strip()
    if not job.isidentifier():
        sys.exit("bad job name")
    os.makedirs("reports", exist_ok=True)
    from .config import SUFFIX
    lines = []
    lock = None
    if os.path.exists(LOCK):
        from nacl.public import PublicKey, SealedBox
        with open(LOCK) as f:
            lock = SealedBox(PublicKey(bytes.fromhex(f.read().strip())))

    def report(text):
        lines.append(clean(text))
        whole = ("\n".join(lines) + "\n").encode()
        with open(f"reports/{job}{SUFFIX}.{'locked' if lock else 'md'}", "wb") as f:
            f.write(lock.encrypt(whole) if lock else whole)

    missing = [n for n in SECRETS if not os.environ.get(n, "").strip()]
    if missing and not os.environ.get("DATA_DIR"):
        report(f"# {job}\n\nNot set in the repository's Actions secrets: {', '.join(missing)}")
        print("some secrets are not set")
        sys.exit(1)

    out, err = sys.stdout, sys.stderr
    if lock:
        print(f"{job}: started", flush=True)
        sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        import_module(f"mlcore.{job}").run(report)
        ok = True
    except BaseException:
        report("\n## Failed\n```\n" + clean(traceback.format_exc())[-4000:] + "\n```")
        if not lock:
            print(clean(traceback.format_exc()))
        ok = False
    sys.stdout, sys.stderr = out, err
    print(f"{job}: {'done' if ok else 'failed, see the report'}")
    sys.exit(0 if ok else 1)


main()
