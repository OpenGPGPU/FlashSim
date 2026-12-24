"""Build workers must stay bounded, fill idle slots, and propagate failure."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from flashsim.arti_model import BUILD_EMBEDDED


def build_fixture(tmp_path, fail="", *, conservative=False, chunk_opt=None, strict_flex=None, pch=False,
                  check_refill=False):
    if not shutil.which("ar") or not shutil.which("xargs"):
        pytest.skip("archive/build tools unavailable")
    model=tmp_path/"model with spaces"
    model.mkdir()
    for name in ("dut.h","arti_rtl_model.h","arti_rtl_model.cpp",
                 "dut_0.cpp","dut_1.cpp","dut_2.cpp","dut_commit.cpp","dut_commit_chunks.cpp",
                 "dut_commit_part000.cpp","dut_commit_helpers.cpp"):
        (model/name).write_text("// fixture\n")
    (model/"dut_commit_helpers.cpp").write_text("// largest source\n"*100)
    if pch:
        (model/"dut.h").write_text("#pragma once\n")
        for path in model.glob("dut_*.cpp"):
            if path.name != "dut_commit_helpers.cpp":
                path.write_text('#include "dut.h"\n' + path.read_text())
    script=model/"build_embedded.sh"
    script.write_text(BUILD_EMBEDDED.replace("__TOP__","Fixture"))
    bindir=tmp_path/"bin"
    bindir.mkdir()
    compiler=bindir/"c++"
    compiler.write_text("#!"+sys.executable+"\n"+'''import os,sys,time,json,fcntl
from pathlib import Path
if "--version" in sys.argv:
    print("clang fixture")
    sys.exit(0)
src=(sys.argv[sys.argv.index("-c")+1] if "-c" in sys.argv else
     sys.argv[sys.argv.index("-x")+2])
def record(event):
    with open(os.environ["BUILD_EVENTS"],"a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps({"event":event,"source":src,"args":sys.argv[1:],"time":time.monotonic()})+"\\n")
record("start")
if os.environ["CHECK_REFILL"]=="1":
    # Hold one compiler slot until the other has actually been reused.
    # A batch barrier or a serial queue must still fail with a bounded wait.
    directory=Path(os.environ["BUILD_EVENTS"]).parent
    (directory/(src+".started")).touch()
    target={"dut_commit_helpers.cpp":"dut_0.cpp", "dut_0.cpp":"dut_2.cpp"}.get(src)
    if target:
        deadline=time.monotonic()+15
        while not (directory/(target+".started")).exists():
            if time.monotonic()>deadline:
                sys.exit("queue failed to start "+target+" while compiling "+src)
            time.sleep(.01)
record("end")
if src==os.environ.get("FAIL_SOURCE"):sys.exit(7)
Path(sys.argv[sys.argv.index("-o")+1]).write_bytes(b"fixture object")
''')
    compiler.chmod(0o755)
    queue_capture=bindir/"xargs"
    real_xargs=shutil.which("xargs")
    queue_capture.write_text("#!"+sys.executable+"\n"+'''import os,sys,json,subprocess
raw=sys.stdin.buffer.read()
with open(os.environ["BUILD_TASKS"],"w") as f:
    json.dump([os.fsdecode(v) for v in raw.split(b"\\0") if v],f)
sys.exit(subprocess.run([REAL_XARGS,*sys.argv[1:]],input=raw).returncode)
'''.replace("REAL_XARGS",repr(real_xargs)))
    queue_capture.chmod(0o755)
    stage=tmp_path/"stage"
    (stage/"hw/misc").mkdir(parents=True)
    events=tmp_path/"events.jsonl"
    env=dict(os.environ,PATH=str(bindir)+os.pathsep+os.environ["PATH"],
             CCACHE_DISABLE="1",QEMU_SRC=str(stage),SKIP_QEMU_REBUILD="1",
             CHECK_REFILL="1" if check_refill else "0",
             FLASHSIM_COMPILE_JOBS="2",BUILD_EVENTS=str(events),
             BUILD_TASKS=str(tmp_path/"queued.json"),FAIL_SOURCE=fail)
    # Test queue and profile argument quoting without invoking a real compiler.
    profile=tmp_path/"profile with spaces.profdata"
    profile.touch()
    env["FLASHSIM_PGO_PROFILE"]=str(profile)
    env.pop("FLASHSIM_PGO_GENERATE",None)
    env.pop("FLASHSIM_CONSERVATIVE_ALIAS",None)
    env.pop("FLASHSIM_COMMIT_CHUNKS_OPT",None)
    env.pop("FLASHSIM_STRICT_FLEX_ARRAYS",None)
    env.pop("FLASHSIM_PRECOMPILED_HEADER",None)
    if conservative:
        env["FLASHSIM_CONSERVATIVE_ALIAS"]="1"
    if chunk_opt is not None:
        env["FLASHSIM_COMMIT_CHUNKS_OPT"]=chunk_opt
    if strict_flex is not None:
        env["FLASHSIM_STRICT_FLEX_ARRAYS"]=strict_flex
    if pch:
        env["FLASHSIM_PRECOMPILED_HEADER"]="1"
        env["TMPDIR"]=str(tmp_path)
    result=subprocess.run(["bash",str(script)],env=env,capture_output=True,text=True)
    rows=[json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    return model,stage,result,rows,profile


def test_build_queue_reuses_a_slot_before_the_oldest_job_finishes(tmp_path):
    model,stage,result,rows,profile=build_fixture(tmp_path,check_refill=True)
    assert result.returncode==0,result.stdout+result.stderr
    assert (stage/"hw/misc/libarti_rtl_model.a").exists()
    active=peak=0
    for row in rows:
        active+=1 if row["event"]=="start" else -1
        peak=max(peak,active)
        assert 0<=active<=2
    assert peak==2 and active==0
    queued=json.loads((model.parent/"queued.json").read_text())
    assert queued[:3]==["dut_commit_helpers.cpp","dut_commit_helpers.o","-O2"]
    members=subprocess.check_output(["ar","-t",str(model/"libarti_rtl_model.a")],text=True).splitlines()
    expected=[p.with_suffix(".o").name for p in sorted(model.glob("dut_*.cpp"))]+["arti_rtl_model.o"]
    assert [name for name in members if not name.startswith("__.SYMDEF")]==expected
    times={(row["source"],row["event"]):row["time"] for row in rows}
    assert times["dut_0.cpp","start"]<times["dut_2.cpp","start"]<times["dut_0.cpp","end"]
    for row in rows:
        if row["event"]!="start":continue
        assert "-fprofile-instr-use="+str(profile) in row["args"]
        assert "-fstrict-flex-arrays=1" not in row["args"]
        expected="-O0" if row["source"]=="dut_commit.cpp" else "-O1" if row["source"]=="arti_rtl_model.cpp" else "-O2"
        assert expected in row["args"]
    assert (model/"libarti_rtl_model.a").exists()


def test_failed_compilation_cannot_publish_an_archive(tmp_path):
    model,stage,result,rows,profile=build_fixture(tmp_path,fail="dut_1.cpp")
    assert result.returncode!=0
    assert not (model/"libarti_rtl_model.a").exists()
    assert not (stage/"hw/misc/libarti_rtl_model.a").exists()
    assert not any(row["source"]=="arti_rtl_model.cpp" for row in rows)


def test_opt_in_alias_and_chunk_flags_reach_each_compiler(tmp_path):
    _,_,result,rows,_=build_fixture(tmp_path,conservative=True,chunk_opt="-O0",strict_flex="1")
    assert result.returncode==0,result.stdout+result.stderr
    starts=[row for row in rows if row["event"]=="start"]
    assert all("-fno-strict-aliasing" in row["args"] for row in starts)
    assert all("-fstrict-flex-arrays=1" in row["args"] for row in starts)
    chunks=next(row for row in starts if row["source"]=="dut_commit_chunks.cpp")
    assert "-O0" in chunks["args"]
    part=next(row for row in starts if row["source"]=="dut_commit_part000.cpp")
    assert "-O0" in part["args"]
    assert "-O2" in next(row for row in starts if row["source"]=="dut_0.cpp")["args"]


def test_invalid_flex_option_fails_before_compiling(tmp_path):
    _,_,result,rows,_=build_fixture(tmp_path,strict_flex="invalid")
    assert result.returncode!=0
    assert "FLASHSIM_STRICT_FLEX_ARRAYS must be 0 or 1" in result.stderr
    assert not rows


def test_pch_keeps_profile_and_flags_per_optimization_level(tmp_path):
    model,stage,result,rows,profile=build_fixture(tmp_path,conservative=True,
        chunk_opt="-O0",strict_flex="1",pch=True)
    assert result.returncode==0,result.stdout+result.stderr
    starts=[row for row in rows if row["event"]=="start"]
    headers=[row for row in starts if row["source"]=="dut.h"]
    assert len(headers)==2
    assert {next(v for v in row["args"] if v in ("-O0","-O2")) for row in headers}=={"-O0","-O2"}
    for row in starts:
        assert "-fprofile-instr-use="+str(profile) in row["args"]
        assert "-fno-strict-aliasing" in row["args"]
        assert "-fstrict-flex-arrays=1" in row["args"]
        if row["source"] in ("dut.h","dut_commit_helpers.cpp","arti_rtl_model.cpp"):
            assert "-include-pch" not in row["args"]
        else:
            index=row["args"].index("-include-pch")
            opt=next(v for v in row["args"] if v in ("-O0","-O2"))
            assert Path(row["args"][index+1]).name==opt[1:]+".pch"
    assert not list(tmp_path.glob("flashsim-pch.*"))
    assert (stage/"hw/misc/libarti_rtl_model.a").exists()


def test_failed_pch_build_cleans_temporary_files_and_cannot_publish(tmp_path):
    model,stage,result,rows,_=build_fixture(tmp_path,fail="dut.h",pch=True)
    assert result.returncode!=0
    assert not (model/"libarti_rtl_model.a").exists()
    assert not (stage/"hw/misc/libarti_rtl_model.a").exists()
    assert not list(tmp_path.glob("flashsim-pch.*"))
