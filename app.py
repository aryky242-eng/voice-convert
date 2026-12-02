import glob, hmac, json, os, re, shutil, subprocess, tempfile, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

st.set_page_config(page_title="تحويل الصوت", page_icon="🎙️", layout="centered")

MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"
USER = "hamo"
LIB = "/tmp/vc/lib"
RES = LIB + "/results"
JOBS = "/tmp/vc/jobs"
TTS_VOICE = "ar-EG-ShakirNeural"
for d in (LIB, RES, JOBS):
    os.makedirs(d, exist_ok=True)

CSS = """
<style>
html{overflow-y:scroll}
.stApp, .stMarkdown, label, .stTextInput, .stTextArea, .stSelectbox{direction:rtl;text-align:right}
.block-container{padding-top:1.2rem;max-width:640px}
audio{width:100%}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- shared backend (survives reruns and closed browsers) ----------------
@st.cache_resource
def backend():
    class B:
        pass
    b = B()
    b.lock = threading.Lock()
    b.executor = ThreadPoolExecutor(max_workers=1)
    b.vc = None
    b.token = st.secrets.get("HF_TOKEN")
    b.repo = st.secrets.get("LIB_REPO")
    b.api = None
    if b.token and b.repo:
        try:
            from huggingface_hub import HfApi, snapshot_download
            b.api = HfApi(token=b.token)
            snapshot_download(repo_id=b.repo, repo_type="dataset", token=b.token, local_dir=LIB)
        except Exception as e:
            print("restore failed", e)
    # jobs that were running when the server restarted lost their inputs
    for p in glob.glob(RES + "/*.json"):
        try:
            m = json.load(open(p))
            if m.get("status") in ("queued", "running"):
                m.update(status="error", error="السيرفر اتعمله ريستارت، ابعت التحويل تاني")
                json.dump(m, open(p, "w"), ensure_ascii=False)
        except Exception:
            pass
    return b


B = backend()


def push(path):
    """Upload one file of the library to the private dataset repo (background)."""
    if not B.api:
        return
    rel = os.path.relpath(path, LIB)

    def go():
        try:
            B.api.upload_file(path_or_fileobj=path, path_in_repo=rel, repo_id=B.repo, repo_type="dataset")
        except Exception as e:
            print("push failed", e)
    threading.Thread(target=go, daemon=True).start()


def drop(rel):
    if not B.api:
        return

    def go():
        try:
            B.api.delete_file(path_in_repo=rel, repo_id=B.repo, repo_type="dataset")
        except Exception as e:
            print("drop failed", e)
    threading.Thread(target=go, daemon=True).start()


def to_wav(path, max_sec, sr):
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-t", str(max_sec),
                        "-ar", str(sr), "-ac", "1", out], capture_output=True, text=True)
    if r.returncode != 0 or os.path.getsize(out) < 1000:
        raise ValueError("bad audio")
    return out


def run_job(jid):
    meta_p = f"{RES}/{jid}.json"
    meta = json.load(open(meta_p))

    def save(**kw):
        meta.update(kw)
        json.dump(meta, open(meta_p, "w"), ensure_ascii=False)
        push(meta_p)

    jdir = f"{JOBS}/{jid}"
    save(status="running", started=time.time())
    try:
        out_path = f"{RES}/{jid}.wav"
        src = f"{jdir}/source.wav"
        if meta["mode"] == "text":
            import asyncio
            import edge_tts
            text = open(f"{jdir}/text.txt", encoding="utf-8").read()
            mp3 = f"{jdir}/tts.mp3"
            asyncio.run(edge_tts.Communicate(text, TTS_VOICE).save(mp3))
            src = to_wav(mp3, 120, 16000)
        else:
            src = to_wav(src, 120, 16000)
        tgt16 = to_wav(f"{jdir}/target.wav", 30, 16000)
        with B.lock:
            if B.vc is None:
                from TTS.api import TTS
                B.vc = TTS(MODEL_NAME, gpu=False)
            B.vc.voice_conversion_to_file(source_wav=src, target_wav=tgt16, file_path=out_path)
        push(out_path)
        save(status="done", finished=time.time())
    except Exception as e:
        save(status="error", error=str(e)[:200], finished=time.time())
    finally:
        shutil.rmtree(jdir, ignore_errors=True)


def voices():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(LIB + "/*.wav"))


def results():
    rows = []
    for p in glob.glob(RES + "/*.json"):
        try:
            rows.append(json.load(open(p)))
        except Exception:
            pass
    rows.sort(key=lambda m: m.get("created", 0), reverse=True)
    return rows


STATUS = {"queued": "في الانتظار", "running": "بيتحول دلوقتي", "done": "جاهز", "error": "فشل"}

# ---------------- login ----------------
if not st.session_state.get("ok"):
    st.title("تسجيل الدخول")
    u = st.text_input("اسم المستخدم")
    p = st.text_input("كلمة السر", type="password")
    if st.button("دخول", type="primary", use_container_width=True):
        good = hmac.compare_digest(u.encode(), USER.encode()) and \
            hmac.compare_digest(p.encode(), st.secrets["VOICE_CLONE_PASSWORD"].encode())
        if good:
            st.session_state["ok"] = True
            st.rerun()
        else:
            st.error("اسم المستخدم أو كلمة السر غلط")
    st.stop()

st.title("تحويل الصوت")
st.caption("التحويل بيكمل في الخلفية حتى لو قفلت الصفحة، والنتايج بتتحفظ في «مكتبة النتائج». "
           "على الاستضافة المجانية التحويل ممكن ياخد كذا دقيقة.")

consent = st.checkbox("أؤكد إن الصوت اللي برفعه صوتي أنا أو صوت شخص وافق إني أستخدمه")

mode = st.radio("طريقة الإدخال", ["صوت", "نص"], horizontal=True)
src_bytes = None
text = ""
if mode == "صوت":
    up = st.file_uploader("ارفع الكلام اللي عايز تحوّله", type=["wav", "mp3", "m4a", "ogg", "webm", "aac", "flac"])
    rec = st.audio_input("أو سجل بالمايك")
    pick = rec or up
    src_bytes = pick.getvalue() if pick else None
else:
    text = st.text_area("اكتب النص (عربي)", height=120, max_chars=1500)

st.subheader("الصوت اللي عايز تنسخه")
vlist = voices()
saved = st.selectbox("الأصوات المحفوظة", [""] + vlist, format_func=lambda x: x or "— اختار —")
tgt_up = st.file_uploader("أو ارفع عينة جديدة (10-30 ثانية)", type=["wav", "mp3", "m4a", "ogg", "webm", "aac", "flac"], key="tgt")
tgt_rec = st.audio_input("أو سجل عينة بالمايك", key="tgtrec")
tgt_pick = tgt_rec or tgt_up
vname = st.text_input("اسم الصوت (لو عايز تحفظه)")

c1, c2 = st.columns(2)
if c1.button("احفظ الصوت", use_container_width=True, disabled=not consent):
    safe = re.sub(r"[^\w\- ]", "", vname or "", flags=re.UNICODE).strip()[:40]
    if not tgt_pick or not safe:
        st.error("اكتب اسم وارفع/سجل عينة")
    else:
        try:
            tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
            tmp.write(tgt_pick.getvalue()); tmp.close()
            w = to_wav(tmp.name, 30, 22050)
            shutil.move(w, f"{LIB}/{safe}.wav")
            push(f"{LIB}/{safe}.wav")
            st.success(f"اتحفظ الصوت: {safe}")
        except ValueError:
            st.error("مش قادر أقرأ الملف الصوتي ده")
if c2.button("امسح الصوت المحدد", use_container_width=True, disabled=not saved):
    p = f"{LIB}/{saved}.wav"
    if os.path.exists(p):
        os.remove(p); drop(f"{saved}.wav")
        st.rerun()

if st.button("حوّل", type="primary", use_container_width=True, disabled=not consent):
    try:
        if saved:
            tsrc, vlabel = f"{LIB}/{saved}.wav", saved
        elif tgt_pick:
            tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
            tmp.write(tgt_pick.getvalue()); tmp.close()
            tsrc, vlabel = to_wav(tmp.name, 30, 22050), "عينة جديدة"
        else:
            raise RuntimeError("اختار صوت محفوظ أو ارفع عينة من الصوت اللي عايز تنسخه")
        if mode == "صوت" and not src_bytes:
            raise RuntimeError("ارفع أو سجل الكلام الأول")
        if mode == "نص" and not text.strip():
            raise RuntimeError("اكتب النص الأول")
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        jdir = f"{JOBS}/{jid}"
        os.makedirs(jdir, exist_ok=True)
        shutil.copy(tsrc, f"{jdir}/target.wav")
        if mode == "نص":
            open(f"{jdir}/text.txt", "w", encoding="utf-8").write(text.strip()[:1500])
        else:
            tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
            tmp.write(src_bytes); tmp.close()
            shutil.move(to_wav(tmp.name, 120, 16000), f"{jdir}/source.wav")
        meta = {"id": jid, "mode": "text" if mode == "نص" else "voice", "voice": vlabel,
                "status": "queued", "created": time.time(), "consent": True}
        json.dump(meta, open(f"{RES}/{jid}.json", "w"), ensure_ascii=False)
        B.executor.submit(run_job, jid)
        st.success("اتبعت للتحويل. تقدر تقفل الصفحة وترجع، والنتيجة هتتحفظ تحت.")
    except ValueError:
        st.error("مش قادر أقرأ الملف الصوتي ده")
    except RuntimeError as e:
        st.error(str(e))

st.subheader("مكتبة النتائج")


@st.fragment(run_every=8)
def library():
    rows = results()
    active = [m for m in rows if m.get("status") in ("queued", "running")]
    st.info(f"في {len(active)} تحويل شغال في الخلفية." if active else "مفيش تحويلات شغالة دلوقتي.")
    for m in rows[:30]:
        t = time.strftime("%m-%d %H:%M", time.gmtime(m.get("created", 0) + 2 * 3600))
        kind = "نص" if m.get("mode") == "text" else "صوت"
        with st.container(border=True):
            st.markdown(f"**{t}** | {kind} | {m.get('voice','')} | {STATUS.get(m.get('status'),'')}")
            wp = f"{RES}/{m['id']}.wav"
            if m.get("status") == "done" and os.path.exists(wp):
                st.audio(wp)
            elif m.get("status") == "error":
                st.caption("فشل: " + m.get("error", ""))
            if m.get("status") in ("done", "error") and st.button("امسح", key="d" + m["id"]):
                for p in (wp, f"{RES}/{m['id']}.json"):
                    if os.path.exists(p):
                        os.remove(p)
                drop(f"results/{m['id']}.wav"); drop(f"results/{m['id']}.json")
                st.rerun()


library()
