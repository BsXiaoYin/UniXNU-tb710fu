"""Replay standby timing and display recovery with simulated board I/O."""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile
import unittest

BOARD = Path(__file__).resolve().parents[1] / "package/Tb710fuInput"


def part(name, start, end):
    body = (BOARD / name).read_text(encoding="utf8")
    pos = body.index(start)
    return body[pos:body.index(end, pos)]


class StandbyStatus(unittest.TestCase):
    def test_panel_time_and_invalid_samples(self):
        source = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>

static uint64_t ticks;
static bool busy, locked, panelOff, gBlEnabled;
static int gBlLastResult, gNoSleepEnabled, gStandbyFail;
static uint32_t gBlPowerGen, gKeepChanges, tb710fu_wake_ready;
static uint32_t gStandbyRequests, gStandbyWill, gStandbyCancelled, gStandbyRestored, gStandbyPowered;
static struct { uint32_t entries, phase, last_reason; } armcpu_sleep_stats;
struct IOLock {} lock;
static IOLock *ensure_bl_lock() { return &lock; }
static bool IOLockTryLock(IOLock *) { assert(!locked); locked = !busy; return locked; }
static void IOLockUnlock(IOLock *) { assert(locked); locked = false; }
static uint64_t mach_absolute_time() { return ticks; }
static bool tb710fu_backlight_is_off() { assert(locked); return panelOff; }
static void absolutetime_to_nanoseconds(uint64_t t, uint64_t *ns) { *ns = 500000 * t; }
"""
        source += part("Tb710fuBacklightPm.cpp", "static uint64_t gBlDarkStart",
                       'extern "C" bool tb710fu_backlight_power(bool on)')
        source += part("Tb710fuInputProbe.cpp", 'extern "C" int tb710fu_no_sleep_get(void)\n{',
                       'extern "C" bool tb710fu_touch_has_fw(void)')
        source += r"""
int main() {
    char text[448];
    auto read = [&]() { auto n = tb710fu_standby_status(text, sizeof(text)); assert(!locked); return n; };
    assert(!read());
    gBlEnabled = true;
    busy = true;
    assert(!read());
    busy = false;
    ticks = 100;
    assert(read());
    assert(strstr(text, "v=1 off=0 edges=0 awake_ms=50 dark_ms=0 "));
    accountPanelEdge(false); panelOff = true;
    ticks = 150;
    assert(read() && strstr(text, "off=1 edges=1 awake_ms=75 dark_ms=25 "));
    assert(read() && strstr(text, "dark_ms=25 "));
    ticks = 99;
    assert(!read());
    ticks = 160;
    accountPanelEdge(true); panelOff = false;
    ticks = 220;
    gBlLastResult = -1;
    assert(!read());
    gBlLastResult = 0;
    ++gBlFailures;
    tb710fu_no_sleep_set(1);
    tb710fu_no_sleep_set(2);
    assert(!tb710fu_standby_status(nullptr, sizeof(text)));
    assert(!tb710fu_standby_status(text, 12));
    assert(read() && strstr(text, "dark_ms=30 failures=1 keep=1 keep_changes=1 "));
    accountPanelEdge(false); panelOff = true;
    ticks = 242;
    tb710fu_no_sleep_set(0);
    armcpu_sleep_stats.entries = 3;
    gStandbyRestored = 2;
    assert(read() && strstr(text, "off=1 edges=3 awake_ms=121 dark_ms=41 failures=1 keep=0 keep_changes=2 "));
    assert(strstr(text, "entries=3 restores=2 powered=0 "));
    const auto length = read();
    assert(length == strlen(text));
}
"""
        self.compile_and_run(source)

    def test_display_ack_and_scanout_both_required(self):
        source = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "../GopPanelPower.h"
using IOLock = int;
IOLock lockWord;
bool held, quiet, withFirmware, canStart, canAck;
unsigned stops, starts, acks, pauses;
uint32_t gSleepScanoutStoppedMask;
char gSleepScanoutReport[160], gSleepSuspendReport[192];
Tb710fuPanelPower gPanelPower{};
IOLock *tb710fuPanelLock() { return &lockWord; }
void IOLockLock(IOLock *) { assert(!held); held = true; }
void IOLockUnlock(IOLock *) { assert(held); held = false; }
void tb710fu_vblank_switch_quiet(bool on) { assert(held && on != quiet); quiet = on; }
bool (*tb710fu_touch_has_fw)() = [] { return withFirmware; };
void IOSleep(unsigned ms) { assert(ms == 2 && held); ++pauses; }
unsigned dsiSendShortDcsPair(uint8_t cmd) {
    assert(held && quiet);
    if (cmd == 0x28) return 1;
    assert(cmd == 0x29);
    ++acks;
    return canAck ? 1 : 5;
}
bool sleepToggleScanout(bool stop) {
    assert(held && quiet);
    if (stop) {
        assert(!gSleepScanoutStoppedMask);
        ++stops;
        gSleepScanoutStoppedMask = 3;
        return true;
    }
    ++starts;
    assert(gSleepScanoutStoppedMask == 3);
    if (canStart) gSleepScanoutStoppedMask = 0;
    return canStart;
}
"""
        source += part("../GopDisplaySupport.cpp", "static unsigned dsiSendShortDcsRetry(",
                       'extern "C" bool tb710fu_touch_has_fw(')
        source += part("../GopDisplaySupport.cpp", 'extern "C" void tb710fu_gop_sleep_suspend(',
                       '/* Lenovo TB710FU NT36532 HFP-DFPS')
        source += r"""
int main() {
    bool ready = false;
    tb710fu_gop_sleep_suspend(); // no firmware, no DCS/INTF stop
    assert(tb710fu_gop_sleep_resume() && !stops && !acks);
    withFirmware = true;
    tb710fu_gop_sleep_suspend();
    assert(!tb710fu_gop_retry_on_power(&ready) && quiet);
    canAck = true;
    assert(!tb710fu_gop_sleep_resume() && !quiet && starts == 2 && acks == 1);
    tb710fu_gop_sleep_suspend(); // preserve unresolved timing engines
    assert(stops == 1 && quiet);
    canStart = true;
    canAck = false;
    assert(!tb710fu_gop_sleep_resume() && !quiet && starts == 3 && acks == 4 && pauses == 2);
    assert(tb710fu_gop_retry_on_power(&ready) && !ready && !held && acks == 7);
    canAck = true;
    assert(tb710fu_gop_retry_on_power(&ready) && ready && acks == 8);
    assert(!tb710fu_gop_retry_on_power(&ready) && !quiet && !held && starts == 3);
    assert(tb710fu_gop_sleep_resume() && acks == 8); // second resume source
}
"""
        self.compile_and_run(source)

    def compile_and_run(self, source):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "standby.cpp"
            exe = path.with_suffix(".exe" if os.name == "nt" else ".out")
            path.write_text(source, encoding="utf8")
            cmd = shlex.split(os.getenv("CXX", "c++")) + shlex.split(os.getenv("CXXFLAGS", ""))
            subprocess.run([*cmd, "-std=c++17", "-I", str(BOARD), str(path), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
