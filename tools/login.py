"""Manual opt-in sign-in for the dedicated local X browser. No credential export."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.plugin_src.pipeline import profile_dir


def main():
    cli = argparse.ArgumentParser(description="在独立的本机浏览器目录中手动登录 X。")
    cli.add_argument("--channel", choices=("chrome", "chromium"), default="chrome")
    args = cli.parse_args()
    folder = profile_dir()
    print("请关闭占用专用目录的插件任务。此窗口由账号持有人手动操作。")
    print("浏览器资料只保存在", folder)
    folder.mkdir(parents=True, exist_ok=True)
    url = "https://x.com/i/flow/login"
    # Use a normal, dedicated Chrome window for user input. No automation,
    # remote debugging or copying state from any existing browser profile.
    if args.channel == "chrome" and sys.platform == "win32":
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if not os.environ.get(key):
                continue
            exe = Path(os.environ[key]) / "Google/Chrome/Application/chrome.exe"
            if exe.is_file():
                print("请在专用窗口手动完成登录，看到主页后正常关闭这个窗口。", flush=True)
                subprocess.run([str(exe), f"--user-data-dir={folder}", "--no-first-run",
                                "--no-default-browser-check", "--new-window", url], check=True)
                return
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            str(folder), channel=args.channel if args.channel == "chrome" else None,
            headless=False, accept_downloads=False, service_workers="block", locale="en-US",
        )
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            input("请在浏览器内完成登录和验证，然后在此按回车保存状态并退出。")
        finally:
            ctx.close()


if __name__ == "__main__":
    main()
