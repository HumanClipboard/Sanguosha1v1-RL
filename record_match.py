# -*- coding: utf-8 -*-
"""
演武台 · 1v1 浏览器牌桌录制脚本（画面 + 系统声音 + 可选热键打点 + 自动合成 MP4）

用法:
  python record_match.py                 # 自动查找「演武台」窗口并开始录制
  python record_match.py --list-audio    # 列出所有可用的系统声音环回设备
  python record_match.py --duration 10   # 限时录制 10 秒（用于测试）
"""

import argparse
import ctypes
import datetime
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import wave

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEPS_DIR = os.path.join(BASE_DIR, '.record', 'deps')
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import cv2  # noqa: E402
import imageio_ffmpeg as ff  # noqa: E402
import numpy as np  # noqa: E402
import pyaudiowpatch as pyaudio  # noqa: E402
import win32con  # noqa: E402
import win32gui  # noqa: E402
from windows_capture import WindowsCapture  # noqa: E402

try:
    import msvcrt
except ImportError:
    msvcrt = None


MAX_DURATION_SAFETY_S = 3 * 3600
LATEST_SESSION_FILE = os.path.join(BASE_DIR, '.record', 'latest_session.txt')


def list_audio_devices():
    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except Exception as e:
            print(f'无法初始化 WASAPI: {e}')
            return 1

        def_out = None
        try:
            def_out = pa.get_device_info_by_index(wasapi['defaultOutputDevice'])
            print(
                f"默认播放设备: [{def_out['index']}] {def_out['name']} "
                f"({int(def_out['defaultSampleRate'])}Hz, {def_out['maxOutputChannels']}ch)"
            )
        except Exception:
            print('默认播放设备: 未检测到')

        print('\n可用的系统声音环回 (WASAPI Loopback) 设备:')
        found = 0
        for lb in pa.get_loopback_device_info_generator():
            found += 1
            is_def = def_out is not None and def_out['name'] in lb['name']
            mark = '  [默认推荐]' if is_def else ''
            print(
                f"  --audio-device {lb['index']:<3d} | {lb['name']} | "
                f"{int(lb['defaultSampleRate'])}Hz {lb['maxInputChannels']}ch{mark}"
            )
        if not found:
            print('  (未找到任何环回设备)')
            return 1
        return 0
    finally:
        pa.terminate()


def find_target_window(title_substr):
    candidates = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd) or ''
        if title_substr not in title:
            return
        cls = win32gui.GetClassName(hwnd) or ''
        is_minimized = bool(win32gui.IsIconic(hwnd))
        is_browser_cls = cls == 'Chrome_WidgetWin_1'
        is_browser_title = ('Chrome' in title) or ('Edge' in title) or ('Chromium' in title)
        score = (
            1 if not is_minimized else 0,
            1 if is_browser_cls else 0,
            1 if is_browser_title else 0,
        )
        candidates.append((score, hwnd, title, cls, is_minimized))

    win32gui.EnumWindows(cb, None)
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, hwnd, title, _, is_minimized = candidates[0]
    if is_minimized:
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.4)
    return hwnd, win32gui.GetWindowText(hwnd)


_USE_DRAW_BORDER_FALSE = True


def create_capture(hwnd):
    if _USE_DRAW_BORDER_FALSE:
        try:
            return WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False)
        except Exception:
            pass
    return WindowsCapture(window_hwnd=hwnd, cursor_capture=False)


def probe_initial_frame(hwnd, timeout_s=10.0):
    global _USE_DRAW_BORDER_FALSE
    last_err = None
    for try_border_false in (True, False):
        _USE_DRAW_BORDER_FALSE = try_border_false
        holder = {'frame': None}
        cap = create_capture(hwnd)

        @cap.event
        def on_closed():
            pass

        @cap.event
        def on_frame_arrived(frame, control):
            if holder['frame'] is None:
                holder['frame'] = frame.frame_buffer.copy()
            control.stop()

        try:
            ctrl = cap.start_free_threaded()
        except Exception as e:
            last_err = e
            if try_border_false and 'border' in str(e).lower():
                continue
            raise

        t0 = time.perf_counter()
        while holder['frame'] is None and time.perf_counter() - t0 < timeout_s:
            time.sleep(0.05)
        try:
            ctrl.stop()
        except Exception:
            pass
        if holder['frame'] is not None:
            return holder['frame']
    if last_err is not None:
        raise last_err
    return None


def detect_top_crop(frame_bgra, target_max_width, manual_top_crop=-1):
    raw_h, raw_w = frame_bgra.shape[:2]

    if manual_top_crop >= 0:
        top_crop = min(max(0, manual_top_crop), max(0, raw_h - 64))
    else:
        scan_h = min(400, raw_h - 1)
        row_means = frame_bgra[:scan_h, :, :3].mean(axis=(1, 2))
        bright_rows = np.where(row_means > 170.0)[0]
        top_crop = 0
        if len(bright_rows) > 0:
            last_bright = int(bright_rows[-1])
            search_end = min(scan_h, last_bright + 12)
            dark_found = None
            for y in range(last_bright + 1, search_end):
                if row_means[y] < 100.0:
                    dark_found = y
                    break
            if dark_found is not None:
                # 稍微跳过 1~2px 的边缘过渡行，并尽量保持缩放后高度为偶数
                top_crop = dark_found

    if raw_w > target_max_width:
        out_w = (target_max_width // 2) * 2
    else:
        out_w = (raw_w // 2) * 2
    scale = out_w / float(raw_w)

    if manual_top_crop < 0 and top_crop > 0:
        # 优先选择 [top_crop, top_crop + 4] 中能使缩放后高度恰好为偶整数的裁切值
        # 对于 3840x2080 窗口，first_dark=242 -> delta=2 -> top_crop=244 -> 1920x918
        chosen = None
        for delta in (2, 0, 1, 3, 4, 5):
            cand = top_crop + delta
            if cand >= raw_h - 64:
                continue
            scaled_h = (raw_h - cand) * scale
            if abs(scaled_h - round(scaled_h)) < 1e-6 and int(round(scaled_h)) % 2 == 0:
                chosen = cand
                break
        if chosen is not None:
            top_crop = chosen

    crop_h = raw_h - top_crop
    out_h = max(2, int(round(crop_h * scale)))
    if out_h % 2 != 0:
        out_h -= 1
    return top_crop, out_w, out_h


def select_video_encoder(ffmpeg_exe, fps):
    gop = str(fps * 2)
    test_cmd = [
        ffmpeg_exe, '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', 'color=c=black:s=256x256:r=30:d=0.05',
        '-frames:v', '1',
        '-pix_fmt', 'yuv420p',
        '-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '16', '-b:v', '0',
        '-f', 'null', '-',
    ]
    try:
        r = subprocess.run(test_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        if r.returncode == 0:
            return 'h264_nvenc', [
                '-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '16', '-b:v', '0', '-g', gop
            ]
    except Exception:
        pass
    return 'libx264', [
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-g', gop
    ]


def rms_to_db(rms):
    if rms <= 1e-6:
        return -96.0
    return max(-96.0, 20.0 * math.log10(rms / 32768.0))


class AudioRecorder:
    def __init__(self, wav_path, device_index=None):
        self.wav_path = wav_path
        self.device_index = device_index
        self.start_evt = threading.Event()
        self.stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.q = queue.Queue()
        self.error = None
        self.meta = {
            'rate': 0,
            'channels': 0,
            'device_index': None,
            'device_name': '',
            't_audio_start': None,
            'frames_written': 0,
            'duration': 0.0,
            'peak_db': -96.0,
        }
        self._lock = threading.Lock()
        self._current_db = -96.0
        self._peak_db = -96.0
        self._thread = None
        self._writer_thread = None

    def get_levels(self):
        with self._lock:
            return self._current_db, self._peak_db

    def start(self, timeout_s=6.0):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.ready_evt.wait(timeout=timeout_s)
        if self.error is not None:
            raise RuntimeError(self.error)
        if not self.ready_evt.is_set():
            raise RuntimeError('WASAPI 环回音频初始化超时')

    def stop(self):
        self.stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=5.0)

    def _find_devices(self, pa):
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi['defaultOutputDevice'])

        loopback = None
        if self.device_index is not None:
            cand = pa.get_device_info_by_index(self.device_index)
            loopback = cand
            # 尝试匹配对应的输出设备用于静音保活
            speaker = default_speakers
            lb_name = cand['name'].replace(' [Loopback]', '').strip()
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                if info.get('maxOutputChannels', 0) > 0 and info.get('hostApi') == wasapi['index']:
                    if info['name'].strip() == lb_name or lb_name in info['name']:
                        speaker = info
                        break
        else:
            speaker = default_speakers
            for lb in pa.get_loopback_device_info_generator():
                if default_speakers['name'] in lb['name']:
                    loopback = lb
                    break
            if loopback is None:
                lbs = list(pa.get_loopback_device_info_generator())
                if lbs:
                    loopback = lbs[0]

        if loopback is None:
            raise RuntimeError('未找到可用的 WASAPI Loopback 环回音频设备')
        return speaker, loopback

    def _writer_loop(self, wf, channels):
        bytes_per_frame = 2 * channels
        frames_written = 0
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                wf.writeframes(item)
                frames_written += len(item) // bytes_per_frame
        finally:
            wf.close()
            self.meta['frames_written'] = frames_written
            if self.meta['rate'] > 0:
                self.meta['duration'] = frames_written / float(self.meta['rate'])

    def _run(self):
        pa = pyaudio.PyAudio()
        keepalive = None
        rec_stream = None
        wf = None
        try:
            speaker, loopback = self._find_devices(pa)
            rate = int(loopback['defaultSampleRate'])
            ch = int(loopback['maxInputChannels'])
            chunk = 1024

            self.meta['rate'] = rate
            self.meta['channels'] = ch
            self.meta['device_index'] = int(loopback['index'])
            self.meta['device_name'] = str(loopback['name'])

            # 打开静音保活流，确保画面安静时 WASAPI 环回时钟不中断
            out_ch = int(speaker.get('maxOutputChannels', 2))
            out_rate = int(speaker.get('defaultSampleRate', rate))
            if out_ch > 0:
                def out_cb(in_data, frame_count, time_info, status):
                    return (b'\x00' * (frame_count * out_ch * 2), pyaudio.paContinue)

                try:
                    keepalive = pa.open(
                        format=pyaudio.paInt16,
                        channels=out_ch,
                        rate=out_rate,
                        output=True,
                        output_device_index=speaker['index'],
                        frames_per_buffer=chunk,
                        stream_callback=out_cb,
                    )
                    keepalive.start_stream()
                except Exception:
                    keepalive = None

            wf = wave.open(self.wav_path, 'wb')
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(rate)

            self._writer_thread = threading.Thread(
                target=self._writer_loop, args=(wf, ch), daemon=True
            )
            self._writer_thread.start()

            def in_cb(in_data, frame_count, time_info, status):
                if in_data:
                    samples = np.frombuffer(in_data, dtype=np.int16)
                    if samples.size > 0:
                        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                        db = rms_to_db(rms)
                        with self._lock:
                            self._current_db = db
                            if self.start_evt.is_set() and db > self._peak_db:
                                self._peak_db = db
                if self.start_evt.is_set() and not self.stop_evt.is_set():
                    if self.meta['t_audio_start'] is None:
                        self.meta['t_audio_start'] = time.perf_counter()
                    self.q.put_nowait(in_data)
                return (None, pyaudio.paContinue)

            rec_stream = pa.open(
                format=pyaudio.paInt16,
                channels=ch,
                rate=rate,
                input=True,
                input_device_index=loopback['index'],
                frames_per_buffer=chunk,
                stream_callback=in_cb,
            )
            rec_stream.start_stream()
            self.ready_evt.set()

            while not self.stop_evt.is_set():
                time.sleep(0.05)
        except Exception as e:
            self.error = str(e)
            self.ready_evt.set()
        finally:
            if rec_stream is not None:
                try:
                    rec_stream.stop_stream()
                    rec_stream.close()
                except Exception:
                    pass
            if keepalive is not None:
                try:
                    keepalive.stop_stream()
                    keepalive.close()
                except Exception:
                    pass
            self.q.put(None)
            if self._writer_thread is not None:
                self._writer_thread.join(timeout=5.0)
            elif wf is not None:
                try:
                    wf.close()
                except Exception:
                    pass
            with self._lock:
                self.meta['peak_db'] = round(self._peak_db, 2)
            pa.terminate()


def format_duration(seconds):
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f'{h:02d}:{m:02d}:{sec:02d}'
    return f'{m:02d}:{sec:02d}'


def make_event_logger(path):
    f = open(path, 'a', encoding='utf-8')

    def log(video_t, evt_type, **extra):
        rec = {
            't': round(float(video_t), 3),
            'wall': time.time(),
            'type': evt_type,
        }
        rec.update(extra)
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        f.flush()

    return f, log


def mux_final_mp4(ffmpeg_exe, raw_video, raw_audio, out_mp4, audio_offset):
    cmd = [ffmpeg_exe, '-hide_banner', '-loglevel', 'error', '-y', '-i', raw_video]
    if abs(audio_offset) > 0.005:
        cmd += ['-itsoffset', f'{audio_offset:.4f}']
    cmd += [
        '-i', raw_audio,
        '-map', '0:v:0',
        '-map', '1:a:0',
        '-c:v', 'copy',
        '-c:a', 'aac', '-b:a', '192k',
        '-shortest',
        '-movflags', '+faststart',
        out_mp4,
    ]
    subprocess.run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description='录制演武台 1v1 浏览器对局牌桌画面与声音')
    parser.add_argument('--title', default='演武台', help='目标浏览器窗口标题关键词（默认: 演武台）')
    parser.add_argument('--fps', type=int, default=60, help='录制帧率（默认: 60）')
    parser.add_argument('--width', type=int, default=1920, help='输出最大宽度（默认: 1920）')
    parser.add_argument('--top-crop', type=int, default=-1, help='手动指定顶部裁切像素（-1 为自动检测）')
    parser.add_argument('--audio-device', type=int, default=None, help='手动指定 WASAPI 环回音频设备索引')
    parser.add_argument('--list-audio', action='store_true', help='列出所有可用 WASAPI 环回设备并退出')
    parser.add_argument('--out-dir', default=None, help='输出目录（默认: .record/sessions/<时间戳>）')
    parser.add_argument('--duration', type=float, default=0.0, help='限时录制秒数（0 表示不限，按 Q 或 Ctrl+C 停止）')
    parser.add_argument('--no-latest', action='store_true', help='不更新 .record/latest_session.txt')
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_audio:
        return list_audio_devices()

    if args.fps <= 0 or args.fps > 120:
        print('错误: --fps 必须在 1~120 之间')
        return 1

    hwnd, win_title = find_target_window(args.title)
    if hwnd is None:
        print(f'未找到标题包含「{args.title}」的可见浏览器窗口。')
        print('请先打开「演武台 · 1v1」网页（确保该标签页处于当前显示状态），然后重新运行本脚本。')
        return 1

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(
        BASE_DIR, '.record', 'sessions', ts
    )
    os.makedirs(out_dir, exist_ok=True)
    stop_flag_path = os.path.join(out_dir, 'stop')
    if os.path.exists(stop_flag_path):
        try:
            os.remove(stop_flag_path)
        except OSError:
            pass

    raw_video_path = os.path.join(out_dir, 'raw_video.mkv')
    raw_audio_path = os.path.join(out_dir, 'raw_audio.wav')
    final_mp4_path = os.path.join(out_dir, 'recording.mp4')
    events_path = os.path.join(out_dir, 'events.jsonl')
    live_jpg_path = os.path.join(out_dir, 'live.jpg')
    live_tmp_path = os.path.join(out_dir, 'live.tmp.jpg')
    status_path = os.path.join(out_dir, 'status.json')
    status_tmp_path = os.path.join(out_dir, 'status.tmp.json')
    meta_path = os.path.join(out_dir, 'meta.json')

    print(f'正在探测窗口画面: [{hwnd}] {win_title} ...')
    first_frame = probe_initial_frame(hwnd, timeout_s=10.0)
    if first_frame is None:
        print('错误: 未能从目标窗口捕获到首帧，请确认窗口未被完全遮挡或最小化后重试。')
        return 1

    raw_h, raw_w = first_frame.shape[:2]
    top_crop, out_w, out_h = detect_top_crop(first_frame, args.width, args.top_crop)
    need_resize = (out_w != raw_w) or (out_h != (raw_h - top_crop))

    cv2.setNumThreads(4)
    ffmpeg_exe = ff.get_ffmpeg_exe()
    encoder_name, encoder_args = select_video_encoder(ffmpeg_exe, args.fps)

    audio_rec = AudioRecorder(raw_audio_path, device_index=args.audio_device)
    try:
        audio_rec.start(timeout_s=6.0)
    except Exception as e:
        print(f'错误: 系统声音环回初始化失败: {e}')
        print('可运行 `python record_match.py --list-audio` 查看可用设备。')
        return 1

    def process_frame(a):
        cropped = a[top_crop:, :, :]
        if need_resize:
            return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return cropped.copy()

    state = {
        'latest': process_frame(first_frame),
        'last_cap_t': time.perf_counter(),
        'tab_away': False,
        'prev_tab_away': False,
        'score_sq': 0,
        'score_yz': 0,
        'voids': 0,
        'markers': 0,
        'history': [],
    }

    cap = create_capture(hwnd)

    @cap.event
    def on_closed():
        pass

    @cap.event
    def on_frame_arrived(frame, control):
        now = time.perf_counter()
        if state['latest'] is not None and (now - state['last_cap_t']) < (0.7 / args.fps):
            return
        cur_title = win32gui.GetWindowText(hwnd) or ''
        if args.title not in cur_title:
            state['tab_away'] = True
            return
        state['tab_away'] = False
        a = frame.frame_buffer
        if a.shape[0] != raw_h or a.shape[1] != raw_w:
            return
        state['latest'] = process_frame(a)
        state['last_cap_t'] = now

    cap_ctrl = cap.start_free_threaded()

    ff_cmd = [
        ffmpeg_exe, '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'bgra', '-s', f'{out_w}x{out_h}', '-r', str(args.fps),
        '-i', '-',
        '-pix_fmt', 'yuv420p',
        *encoder_args,
        '-y', raw_video_path,
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    events_file, log_event = make_event_logger(events_path)
    interactive = msvcrt is not None and sys.stdin.isatty()

    print('=' * 68)
    print('  演武台 · 1v1 对局录制已开始')
    print('=' * 68)
    print(f'  目标窗口 : {win_title} (HWND={hwnd})')
    print(f'  原始画面 : {raw_w}x{raw_h}  |  顶部裁切: {top_crop}px  |  输出画面: {out_w}x{out_h} @ {args.fps}fps')
    print(f'  视频编码 : {encoder_name}')
    print(f"  声音设备 : [{audio_rec.meta['device_index']}] {audio_rec.meta['device_name']} "
          f"({audio_rec.meta['rate']}Hz, {audio_rec.meta['channels']}ch)")
    print(f'  输出目录 : {out_dir}')
    if args.duration > 0:
        print(f'  限时模式 : {args.duration:.1f} 秒后自动停止')
    print('-' * 68)
    print('  可选快捷键（不按也可以直接录，剪辑时我会自动识别）:')
    print('    Q / Ctrl+C    : 停止录制并自动合成 recording.mp4')
    print('    Enter / Space : 标记新局开始 / 重要节点')
    print('    1             : 标记「标孙权」胜 (+1)')
    print('    2             : 标记「4血英姿」胜 (+1)')
    print('    R             : 标记上一局作废 / 重开')
    print('    U             : 撤销最近一次比分或作废标记')
    print('=' * 68, flush=True)

    timer_high_res = False
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
        timer_high_res = True
    except Exception:
        pass

    t_video_start = time.perf_counter()
    audio_rec.start_evt.set()
    log_event(
        0.0, 'start',
        window_title=win_title, hwnd=hwnd,
        raw_size=[raw_w, raw_h], top_crop=top_crop, out_size=[out_w, out_h],
        fps=args.fps, encoder=encoder_name,
        audio_device=audio_rec.meta['device_name'],
    )

    frame_count = 0
    max_frames = int(round(args.fps * (args.duration if args.duration > 0 else MAX_DURATION_SAFETY_S)))
    stop_reason = 'completed'

    def print_note(msg):
        if interactive:
            sys.stdout.write('\r' + ' ' * 96 + '\r')
        print(msg, flush=True)

    def handle_key(ch, video_t):
        nonlocal stop_reason
        if ch in (b'q', b'Q'):
            stop_reason = 'user_key_q'
            return True
        if ch in (b'\r', b'\n', b' '):
            state['markers'] += 1
            log_event(video_t, 'marker', index=state['markers'])
            print_note(f'  [{format_duration(video_t)}] 已标记节点 #{state["markers"]}')
        elif ch == b'1':
            state['score_sq'] += 1
            state['history'].append('sq')
            log_event(video_t, 'win', winner='标孙权', score=[state['score_sq'], state['score_yz']])
            print_note(f'  [{format_duration(video_t)}] 标孙权 +1  ->  当前比分 {state["score_sq"]} : {state["score_yz"]}')
        elif ch == b'2':
            state['score_yz'] += 1
            state['history'].append('yz')
            log_event(video_t, 'win', winner='4血英姿', score=[state['score_sq'], state['score_yz']])
            print_note(f'  [{format_duration(video_t)}] 4血英姿 +1  ->  当前比分 {state["score_sq"]} : {state["score_yz"]}')
        elif ch in (b'r', b'R'):
            state['voids'] += 1
            state['history'].append('void')
            log_event(video_t, 'void', count=state['voids'])
            print_note(f'  [{format_duration(video_t)}] 已标记上一局作废/重开 (累计作废 {state["voids"]})')
        elif ch in (b'u', b'U'):
            if not state['history']:
                print_note(f'  [{format_duration(video_t)}] 无可撤销的标记')
            else:
                last = state['history'].pop()
                if last == 'sq':
                    state['score_sq'] = max(0, state['score_sq'] - 1)
                elif last == 'yz':
                    state['score_yz'] = max(0, state['score_yz'] - 1)
                elif last == 'void':
                    state['voids'] = max(0, state['voids'] - 1)
                log_event(video_t, 'undo', undone=last, score=[state['score_sq'], state['score_yz']], voids=state['voids'])
                print_note(f'  [{format_duration(video_t)}] 已撤销 ({last})  ->  当前比分 {state["score_sq"]} : {state["score_yz"]}')
        return False

    try:
        for i in range(max_frames):
            video_t = i / float(args.fps)

            # 检查标签页切换事件
            if state['tab_away'] != state['prev_tab_away']:
                state['prev_tab_away'] = state['tab_away']
                if state['tab_away']:
                    log_event(video_t, 'tab_away')
                    print_note(f'  [{format_duration(video_t)}] 检测到切离演武台标签页，已定格保持最后一帧牌桌画面')
                else:
                    log_event(video_t, 'tab_back')
                    print_note(f'  [{format_duration(video_t)}] 已切回演武台标签页，恢复实时画面')

            # 检查键盘热键
            if interactive:
                quit_now = False
                while msvcrt.kbhit():
                    ch = msvcrt.getch()
                    if ch in (b'\x00', b'\xe0'):
                        if msvcrt.kbhit():
                            msvcrt.getch()
                        continue
                    if handle_key(ch, video_t):
                        quit_now = True
                        break
                if quit_now:
                    break

            frame = state['latest']
            ff_proc.stdin.write(memoryview(frame))
            frame_count = i + 1

            # 每秒刷新一次预览图、状态文件和命令行状态条
            if i % args.fps == 0:
                if os.path.exists(stop_flag_path):
                    stop_reason = 'stop_file'
                    break
                try:
                    cv2.imwrite(live_tmp_path, frame[:, :, :3])
                    os.replace(live_tmp_path, live_jpg_path)
                except OSError:
                    pass

                cur_db, peak_db = audio_rec.get_levels()
                wall_elapsed = time.perf_counter() - t_video_start
                try:
                    with open(status_tmp_path, 'w', encoding='utf-8') as sf:
                        json.dump({
                            'frame': frame_count,
                            'video_t': round(video_t, 2),
                            'wall_t': round(wall_elapsed, 2),
                            'audio_db': round(cur_db, 1),
                            'audio_peak_db': round(peak_db, 1),
                            'tab_away': state['tab_away'],
                            'score': [state['score_sq'], state['score_yz']],
                            'voids': state['voids'],
                            'markers': state['markers'],
                        }, sf, ensure_ascii=False)
                    os.replace(status_tmp_path, status_path)
                except OSError:
                    pass

                if interactive:
                    snd_tag = '有声音' if cur_db > -55.0 else '静音'
                    away_tag = ' [已切出]' if state['tab_away'] else ''
                    line = (
                        f'\r  录制中 {format_duration(video_t)} | 帧 {frame_count:6d} | '
                        f'音量 {cur_db:5.1f}dB [{snd_tag}] | '
                        f'比分 {state["score_sq"]}:{state["score_yz"]}{away_tag}   '
                    )
                    sys.stdout.write(line)
                    sys.stdout.flush()

            target_t = t_video_start + (i + 1) / float(args.fps)
            rem = target_t - time.perf_counter()
            if rem > 0.003:
                time.sleep(rem - 0.002)
            while time.perf_counter() < target_t:
                pass
    except KeyboardInterrupt:
        stop_reason = 'ctrl_c'
    except BrokenPipeError:
        stop_reason = 'ffmpeg_pipe_broken'
    finally:
        if timer_high_res:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
        if interactive:
            sys.stdout.write('\n')
            sys.stdout.flush()
        print('正在停止录制并封装视频，请稍候...', flush=True)

        audio_rec.stop()
        try:
            ff_proc.stdin.close()
        except Exception:
            pass
        ff_proc.wait()
        try:
            cap_ctrl.stop()
        except Exception:
            pass

        video_duration = frame_count / float(args.fps)
        t_audio_start = audio_rec.meta.get('t_audio_start')
        audio_offset = (t_audio_start - t_video_start) if t_audio_start is not None else 0.0

        log_event(
            video_duration, 'stop',
            reason=stop_reason, frames=frame_count,
            score=[state['score_sq'], state['score_yz']], voids=state['voids'],
        )
        events_file.close()

        mux_ok = False
        mux_error = None
        if os.path.exists(raw_video_path) and os.path.exists(raw_audio_path) and frame_count > 0:
            try:
                mux_final_mp4(ffmpeg_exe, raw_video_path, raw_audio_path, final_mp4_path, audio_offset)
                mux_ok = True
            except Exception as e:
                mux_error = str(e)

        meta = {
            'out_dir': out_dir,
            'final_mp4': final_mp4_path if mux_ok else None,
            'raw_video': raw_video_path,
            'raw_audio': raw_audio_path,
            'events': events_path,
            'window_title': win_title,
            'hwnd': hwnd,
            'raw_size': [raw_w, raw_h],
            'top_crop': top_crop,
            'out_size': [out_w, out_h],
            'fps': args.fps,
            'encoder': encoder_name,
            'frames': frame_count,
            'video_duration': round(video_duration, 3),
            'audio_rate': audio_rec.meta['rate'],
            'audio_channels': audio_rec.meta['channels'],
            'audio_device': audio_rec.meta['device_name'],
            'audio_duration': round(audio_rec.meta['duration'], 3),
            'audio_frames_written': audio_rec.meta['frames_written'],
            'audio_offset': round(audio_offset, 4),
            'audio_peak_db': audio_rec.meta['peak_db'],
            'score': {'标孙权': state['score_sq'], '4血英姿': state['score_yz']},
            'voids': state['voids'],
            'markers': state['markers'],
            'stop_reason': stop_reason,
            'mux_ok': mux_ok,
            'mux_error': mux_error,
        }
        with open(meta_path, 'w', encoding='utf-8') as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)

        if mux_ok and not args.no_latest:
            os.makedirs(os.path.dirname(LATEST_SESSION_FILE), exist_ok=True)
            with open(LATEST_SESSION_FILE, 'w', encoding='utf-8') as lf:
                lf.write(out_dir + '\n')

    print('=' * 68)
    if mux_ok:
        size_mb = os.path.getsize(final_mp4_path) / (1024 * 1024)
        print('  录制完成！')
        print(f'  成片文件 : {final_mp4_path} ({size_mb:.2f} MB)')
        print(f'  时长信息 : 视频 {format_duration(video_duration)} ({video_duration:.2f}s) | '
              f'音频 {audio_rec.meta["duration"]:.2f}s | 同步偏移 {audio_offset:+.3f}s')
        print(f'  峰值音量 : {audio_rec.meta["peak_db"]:.1f} dB')
        print(f'  手动比分 : 标孙权 {state["score_sq"]} : {state["score_yz"]} 4血英姿 (作废 {state["voids"]})')
        if audio_rec.meta['peak_db'] < -60.0:
            print('  [提醒] 本次录制峰值音量低于 -60 dB，可能没有录到游戏声音！')
            print('         请检查网页是否静音，或运行 --list-audio 确认输出设备。')
        print('-' * 68)
        print('  录完后直接告诉我“剪辑刚才的录像”，我就能自动裁剪多余操作并加上实时比分！')
    else:
        print(f'  警告: 自动合成 MP4 失败: {mux_error}')
        print(f'  原始文件保留在: {out_dir}')
    print('=' * 68)
    return 0 if mux_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
