import os
import sys
import time
import queue
import logging
import warnings
import threading

# Windows 환경에서 특수 유니코드 문자 터미널 출력 시 cp949 인코딩 에러 크래시 원천 방어
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(errors='replace')
        sys.stderr.reconfigure(errors='replace')
    except Exception:
        pass

# Hugging Face 및 Windows 환경 관련 비본질적인 경고 메시지(심링크 미지원, 미인증 등) 콘솔 노출 차단
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# Windows 환경에서 pip로 설치된 CUDA 12 관련 DLL들이 인식되도록 DLL 디렉토리로 동적 등록 (sys.path 및 sys.prefix 전체 탐색)
if sys.platform == "win32":
    cuda_paths = []
    # 모든 탐색 후보군 리스트 생성
    search_dirs = list(sys.path)
    if sys.prefix not in search_dirs:
        search_dirs.append(sys.prefix)
        
    for p in search_dirs:
        if not p:
            continue
        # site-packages 하위 또는 python 설치 루트 기준 Lib\site-packages 탐색
        base_dirs = []
        if "site-packages" in p:
            base_dirs.append(p)
        else:
            base_dirs.append(os.path.join(p, "Lib", "site-packages"))
            base_dirs.append(os.path.join(p, "lib", "site-packages"))
            
        for base in base_dirs:
            for pkg in ["cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"]:
                bin_path = os.path.join(base, "nvidia", pkg, "bin")
                if os.path.exists(bin_path) and bin_path not in cuda_paths:
                    cuda_paths.append(bin_path)
                    
    # DLL 탐색 디렉토리 등록 및 PATH 환경변수 추가 (CTranslate2 이중 보완)
    for path in cuda_paths:
        try:
            os.add_dll_directory(path)
            os.environ["PATH"] = path + os.pathsep + os.environ["PATH"]
        except Exception:
            pass

import customtkinter as ctk
from tkinter import filedialog
from faster_whisper import WhisperModel
from tqdm.auto import tqdm

# Hugging Face 다운로드 진행률을 GUI 큐로 전달하는 커스텀 tqdm 클래스
class GUIProgressTqdm(tqdm):
    queue_ref = None
    progress_offset = 0.0
    progress_scale = 1.0
    
    def __init__(self, *args, **kwargs):
        # Hugging Face 내부의 원래 tqdm 초기화 동작 수행
        super().__init__(*args, **kwargs)
        
        self.last_pct = -1.0
        self.dl_started = False

    def update(self, n=1):
        # 원래 tqdm의 상태 업데이트(n 증가 등) 진행
        super().update(n)
        
        # total이 __init__ 시점에는 None이거나 0이었다가 나중에 동적으로 갱신될 수 있으므로 매번 확인
        total = self.total or 0
        if total > 0 and GUIProgressTqdm.queue_ref:
            pct = (self.n / total) * 100
            # 동적 오프셋 및 스케일 적용하여 전체 진행률 산정
            scaled_pct = GUIProgressTqdm.progress_offset + (pct * GUIProgressTqdm.progress_scale)
            if scaled_pct - self.last_pct >= 0.5 or scaled_pct >= 100:
                self.last_pct = scaled_pct
                
                # dl_start를 아직 보내지 않았다면 동적으로 전송
                if not self.dl_started:
                    self.dl_started = True
                    GUIProgressTqdm.queue_ref.put(("dl_start", self.desc or "Downloading"))
                    
                GUIProgressTqdm.queue_ref.put(("dl_progress", scaled_pct))

    def close(self):
        # 원래 tqdm 리소스 정리
        super().close()
        if self.dl_started and GUIProgressTqdm.queue_ref:
            GUIProgressTqdm.queue_ref.put(("dl_close", None))


# 기본 테마 및 색상 설정
ctk.set_appearance_mode("System")  # "System", "Dark", "Light"
ctk.set_default_color_theme("blue")  # "blue", "green", "dark-blue"

class STTWhisperApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # 상태 변수 설정
        self.is_initializing = True
        self.selected_file_paths = []
        self.msg_queue = queue.Queue()  # 백그라운드 스레드 통신용 큐
        self.cancel_event = threading.Event()  # 변환 중단 제어용 이벤트
        self.transcription_start_time = 0.0  # 작업 소요 시간 측정용
        self.file_start_time = 0.0  # 개별 파일 시작 시간 기록용
        self.active_model = None  # GC 해제 방지용 모델 참조 보존용
        self.active_segments = None  # GC 해제 방지용 세그먼트 제너레이터 참조 보존용
        self.user_autosave_state = False  # 사용자 수동 자동 저장 설정 상태 보존 변수
        self.server_process = None  # llama-server 백그라운드 프로세스 보존용

        self.title("Local Whisper STT (MP3 to TXT) 1.0")
        self.geometry("600x700")
        self.minsize(500, 600)

        # 전체 레이아웃 (3개의 행으로 구성: 상단, 중앙, 하단)
        self.grid_rowconfigure(0, weight=0) # 상단: 입력 및 설정 영역
        self.grid_rowconfigure(1, weight=0) # 중앙: 실행 및 상태 영역
        self.grid_rowconfigure(2, weight=1) # 하단: 결과 출력 및 저장 영역 (창 크기 조절시 자동 확장)
        self.grid_columnconfigure(0, weight=1)

        # 각 프레임 생성 함수 호출
        self.create_top_frame()
        self.create_center_frame()
        self.create_bottom_frame()
        self.is_initializing = False

        # 모든 프레임 로딩 완료 후 안전하게 동기화 호출
        self.on_model_select(self.combo_model.get())

        # 큐 폴링(Polling) 루프 시작
        self.poll_queue()

        # 애플리케이션 종료 프로토콜 등록
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def create_top_frame(self):
        """상단 프레임: 입력 및 설정 영역 (Input & Settings Frame)"""
        self.top_frame = ctk.CTkFrame(self)
        self.top_frame.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        
        self.top_frame.grid_columnconfigure(1, weight=1)
        self.top_frame.grid_columnconfigure(3, weight=1)

        # 1. 파일 선택 섹션
        self.btn_select_file = ctk.CTkButton(self.top_frame, text="MP3 파일 선택", command=self.select_file)
        self.btn_select_file.grid(row=0, column=0, padx=15, pady=(15, 10), sticky="w")

        self.lbl_file_path = ctk.CTkLabel(self.top_frame, text="선택된 파일 없음", anchor="w")
        self.lbl_file_path.grid(row=0, column=1, columnspan=3, padx=15, pady=(15, 10), sticky="ew")

        # 2. 모델 설정 섹션 (가로로 배치)
        self.lbl_model = ctk.CTkLabel(self.top_frame, text="모델 크기:")
        self.lbl_model.grid(row=1, column=0, padx=(15, 5), pady=(5, 10), sticky="e")
        
        # 모델 콤보박스는 나중에 update_model_combobox_list에서 채워지므로 빈 리스트로 초기 생성
        self.combo_model = ctk.CTkComboBox(self.top_frame, values=[], command=self.on_model_select)
        self.combo_model.grid(row=1, column=1, padx=(5, 15), pady=(5, 10), sticky="ew")

        self.lbl_device = ctk.CTkLabel(self.top_frame, text="연산 장치:")
        self.lbl_device.grid(row=1, column=2, padx=(15, 5), pady=(5, 10), sticky="e")
        
        # CUDA 사용 가능 여부 자동 감지하여 기본 디바이스 추천 설정
        import ctranslate2
        cuda_supported = ctranslate2.get_cuda_device_count() > 0
        default_device = "CUDA" if cuda_supported else "CPU"
        
        self.combo_device = ctk.CTkComboBox(self.top_frame, values=["CPU", "CUDA"])
        self.combo_device.set(default_device)
        self.combo_device.grid(row=1, column=3, padx=(5, 15), pady=(5, 10), sticky="ew")

        # 3. 화면 테마 동적 변경 섹션
        self.lbl_theme = ctk.CTkLabel(self.top_frame, text="화면 테마:")
        self.lbl_theme.grid(row=2, column=0, padx=(15, 5), pady=(5, 15), sticky="e")
        
        self.combo_theme = ctk.CTkComboBox(self.top_frame, values=["System", "Dark", "Light"], command=self.change_theme)
        self.combo_theme.set("System")
        self.combo_theme.grid(row=2, column=1, padx=(5, 15), pady=(5, 15), sticky="ew")

        # 4. 모델 다운로드 버튼 (우측 가로 영역에 최적 배치)
        self.btn_download = ctk.CTkButton(self.top_frame, text="선택 모델 다운로드", command=self.download_selected_model)
        self.btn_download.grid(row=2, column=2, columnspan=2, padx=(15, 15), pady=(5, 15), sticky="ew")

        # 캐시된 다운로드 리스트에 맞추어 모델 목록 초기 로딩 (마지막 선택 이력 복구)
        last_model = self.load_config()
        self.combo_model.set(last_model)
        self.update_model_combobox_list()

    def load_config(self):
        """저장된 마지막 선택 모델 및 설정 불러오기 (기본값: base)"""
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
        self.user_autosave_state = False  # 기본값 설정
        if os.path.exists(config_path):
            try:
                import json
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                    self.llama_server_url = config.get("llama_server_url", "http://localhost:8080")
                    self.llama_server_bin = config.get("llama_server_bin", "")
                    self.gemma_model_file = config.get("gemma_model_file", "")
                    self.gemma_mmproj_file = config.get("gemma_mmproj_file", "")
                    self.user_autosave_state = config.get("auto_save", False)
                    return config.get("last_model", "base")
            except Exception:
                pass
        self.llama_server_url = "http://localhost:8080"
        self.llama_server_bin = ""
        self.gemma_model_file = ""
        self.gemma_mmproj_file = ""
        return "base"

    def save_config(self, model_name=None, server_url=None, server_bin=None, model_file=None, mmproj_file=None, auto_save=None):
        """현재 선택 모델 및 설정을 파일에 보존"""
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
        try:
            import json
            config = {}
            if os.path.exists(config_path):
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
            if model_name is not None:
                config["last_model"] = model_name
            if server_url is not None:
                config["llama_server_url"] = server_url
                self.llama_server_url = server_url
            if server_bin is not None:
                config["llama_server_bin"] = server_bin
                self.llama_server_bin = server_bin
            if model_file is not None:
                config["gemma_model_file"] = model_file
                self.gemma_model_file = model_file
            if mmproj_file is not None:
                config["gemma_mmproj_file"] = mmproj_file
                self.gemma_mmproj_file = mmproj_file
            if auto_save is not None:
                config["auto_save"] = auto_save
                
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
        except Exception:
            pass

    def change_theme(self, new_theme):
        """테마(System, Dark, Light) 동적 변경"""
        ctk.set_appearance_mode(new_theme)

    def on_closing(self):
        """애플리케이션 종료 시 백그라운드 서버 정리 및 종료"""
        self.stop_llama_server()
        self.destroy()

    def parse_start_time_from_filename(self, filename):
        """파일명에서 녹음 시작 시각(%Y %M %D %h %m %s)을 파싱하여 datetime 객체로 반환"""
        import re
        from datetime import datetime
        
        name_without_ext = os.path.splitext(filename)[0]
        
        # 1. 14자리 연속 숫자 검출 (예: 20260520120000)
        match_14 = re.search(r'\b(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})\b', name_without_ext)
        if match_14:
            try:
                return datetime(*map(int, match_14.groups()))
            except Exception:
                pass
                
        # 2. 8자리와 6자리 숫자 조합 검출 (예: 20260520_120000)
        match_8_6 = re.search(r'\b(\d{4})(\d{2})(\d{2})\D+(\d{2})(\d{2})(\d{2})\b', name_without_ext)
        if match_8_6:
            try:
                return datetime(*map(int, match_8_6.groups()))
            except Exception:
                pass
                
        # 3. 구분자로 분리된 6개 숫자 검출 (예: 2026 05 20 12 00 00)
        numbers = re.findall(r'\d+', name_without_ext)
        if len(numbers) >= 6:
            try:
                year = int(numbers[0])
                month = int(numbers[1])
                day = int(numbers[2])
                hour = int(numbers[3])
                minute = int(numbers[4])
                second = int(numbers[5])
                
                if year < 100:
                    year += 2000
                return datetime(year, month, day, hour, minute, second)
            except Exception:
                pass
                
        return None

    def format_actual_timestamp(self, start_time, seconds):
        """시작 시각에 경과 시간(초)을 더해 실제 녹음 시각 [HH:MM:SS] 형식으로 반환"""
        from datetime import timedelta
        if start_time:
            actual_time = start_time + timedelta(seconds=int(seconds))
            return f"[{actual_time.strftime('%H:%M:%S')}]"
        else:
            h, remainder = divmod(int(seconds), 3600)
            m, s = divmod(remainder, 60)
            return f"[{h:02d}:{m:02d}:{s:02d}]"

    def find_llama_server(self):
        """시스템 및 프로젝트 디렉토리에서 llama-server.exe 검색"""
        # 1. config.json에서 저장된 경로 확인
        if hasattr(self, 'llama_server_bin') and self.llama_server_bin and os.path.exists(self.llama_server_bin):
            return os.path.abspath(self.llama_server_bin)
            
        # 2. C:\llama.cpp\llama-server.exe 확인
        c_llama = r"C:\llama.cpp\llama-server.exe"
        if os.path.exists(c_llama):
            return os.path.abspath(c_llama)
            
        # 3. 프로젝트 디렉토리의 models/llama-server.exe 확인
        proj_dir = os.path.dirname(os.path.abspath(__file__))
        proj_llama = os.path.join(proj_dir, "models", "llama-server.exe")
        if os.path.exists(proj_llama):
            return os.path.abspath(proj_llama)
            
        # 4. system PATH에서 llama-server.exe 검색
        import shutil
        path_llama = shutil.which("llama-server.exe")
        if path_llama:
            return os.path.abspath(path_llama)
            
        # 5. 찾을 수 없는 경우 파일 탐색기로 수동 지정 요청
        from tkinter import messagebox
        messagebox.showinfo("Llama Server 파일 탐색", "시스템에서 llama-server.exe를 자동으로 찾을 수 없습니다.\n수동으로 파일을 지정해 주세요.")
        llama_bin = filedialog.askopenfilename(
            initialdir="C:\\",
            title="llama-server.exe 실행 파일을 선택해 주세요",
            filetypes=[("Executable Files", "*.exe"), ("All Files", "*.*")]
        )
        if llama_bin and os.path.exists(llama_bin):
            llama_bin = os.path.normpath(llama_bin)
            self.save_config(server_bin=llama_bin)
            return llama_bin
            
        return None

    def start_llama_server(self, model_key, device="cuda"):
        """Gemma 모델 연동용 llama-server를 백그라운드에서 완전 침묵(CREATE_NO_WINDOW) 모드로 가동"""
        import requests
        import subprocess
        
        # 이미 서버가 동작 중인지 확인 (Ping)
        current_url = getattr(self, "llama_server_url", "http://localhost:8080")
        try:
            requests.get(current_url, timeout=1.0)
            print(f"[Llama-Server] 기존 서버가 이미 구동 중입니다: {current_url}")
            return True
        except Exception:
            pass
            
        # llama-server.exe 찾기
        llama_bin = self.find_llama_server()
        if not llama_bin:
            self.msg_queue.put(("error", "llama-server.exe를 찾을 수 없어 Gemma 모델 구동에 실패했습니다."))
            return False
            
        # 모델 및 프로젝터 파일 경로 설정
        models_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
        
        # 윈도우 환경에서 비ASCII(한글 등) 경로로 인한 llama-server 파일 로드 에러 방지를 위해 C:\Users\Public\stt_models_junction 분기 적용
        server_models_dir = models_dir
        if sys.platform == "win32":
            junction_dir = r"C:\Users\Public\stt_models_junction"
            try:
                import subprocess
                if os.path.exists(junction_dir):
                    subprocess.run(["cmd", "/c", "rmdir", junction_dir], creationflags=0x08000000, timeout=2)
                
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", junction_dir, models_dir],
                    creationflags=0x08000000,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=2
                )
                if os.path.exists(junction_dir):
                    server_models_dir = junction_dir
                    # 만약 llama_bin도 models_dir 내에 있다면 junction 경로로 치환
                    if llama_bin.startswith(models_dir):
                        llama_bin = llama_bin.replace(models_dir, server_models_dir)
                    print(f"[Llama-Server] 한글 경로 우회를 위한 Public Junction 경로 적용: {server_models_dir}")
            except Exception as ex:
                print(f"[Llama-Server] Junction 생성 실패: {str(ex)}")

        if "e2b" in model_key.lower():
            model_file = os.path.join(models_dir, "gemma-4-E2B-it-Q4_K_M.gguf")
            mmproj_file = os.path.join(models_dir, "mmproj-google_gemma-4-E2B-it-f16.gguf")
            
            server_model_file = os.path.join(server_models_dir, "gemma-4-E2B-it-Q4_K_M.gguf")
            server_mmproj_file = os.path.join(server_models_dir, "mmproj-google_gemma-4-E2B-it-f16.gguf")
        elif "e4b" in model_key.lower():
            model_file = os.path.join(models_dir, "gemma-4-E4B-it-Q4_K_M.gguf")
            mmproj_file = os.path.join(models_dir, "mmproj-google_gemma-4-E4B-it-f16.gguf")
            
            server_model_file = os.path.join(server_models_dir, "gemma-4-E4B-it-Q4_K_M.gguf")
            server_mmproj_file = os.path.join(server_models_dir, "mmproj-google_gemma-4-E4B-it-f16.gguf")
        else:
            self.msg_queue.put(("error", f"지원하지 않는 Gemma 모델 키입니다: {model_key}"))
            return False
            
        if not os.path.exists(model_file) or not os.path.exists(mmproj_file):
            self.msg_queue.put(("error", f"Gemma 모델 파일 또는 mmproj 프로젝터 파일이 존재하지 않습니다.\n모델: {model_file}\n프로젝터: {mmproj_file}"))
            return False
            
        # 기존 프로세스 정리
        self.stop_llama_server()
        
        # llama-server 실행
        cmd = [
            llama_bin,
            "--model", server_model_file,
            "--mmproj", server_mmproj_file,
            "--port", "8080",
            "--ctx-size", "2048",
            "--fit", "off"
        ]
        
        # CPU 연산 모드 설정 적용 (VRAM 부족 OOM 시 CPU 모드 강제 실행)
        if device.lower() == "cpu":
            cmd.extend(["-ngl", "0", "--no-mmproj-offload"])
            
        print(f"[Llama-Server 기동] 명령어: {' '.join(cmd)}")
        self.msg_queue.put(("status", "상태: 백그라운드 Llama-Server를 구동하는 중..."))
        
        try:
            # CREATE_NO_WINDOW (0x08000000) 플래그를 사용하여 완벽히 침묵 기동
            self.server_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=0x08000000
            )
        except Exception as e:
            self.msg_queue.put(("error", f"Llama-Server 백그라운드 프로세스 기동 실패: {str(e)}"))
            return False
            
        # 포트 활성화 여부 대기 및 헬스 체크 (최대 10초 대기)
        for i in range(1, 11):
            if self.cancel_event.is_set():
                self.stop_llama_server()
                return False
            self.msg_queue.put(("status", f"상태: 백그라운드 Llama-Server 부팅 대기 중 ({i}/10초)..."))
            # 프로세스가 이미 죽었는지 체크
            if self.server_process.poll() is not None:
                _, stderr_data = self.server_process.communicate()
                err_text = stderr_data.decode("utf-8", errors="ignore")
                self.msg_queue.put(("error", f"Llama-Server가 기동 도중 비정상 종료되었습니다.\n\n에러 콘솔 내용:\n{err_text}"))
                self.server_process = None
                return False
            try:
                # 헬스 체크
                resp = requests.get("http://localhost:8080/health", timeout=1.0)
                if resp.status_code == 200:
                    print("[Llama-Server] 서버가 성공적으로 기동되었습니다!")
                    self.save_config(server_url="http://localhost:8080")
                    return True
            except Exception:
                pass
            time.sleep(1.0)
            
        # 타임아웃
        self.stop_llama_server()
        self.msg_queue.put(("error", "Llama-Server 부팅 시간(10초)을 초과하여 연결에 실패했습니다."))
        return False

    def stop_llama_server(self):
        """가동 중인 llama-server 백그라운드 프로세스를 확실하게 종료"""
        # 1. 보존된 프로세스 핸들이 있으면 종료 시도
        if hasattr(self, 'server_process') and self.server_process is not None:
            try:
                self.server_process.terminate()
                self.server_process.wait(timeout=2)
            except Exception:
                try:
                    self.server_process.kill()
                except Exception:
                    pass
            self.server_process = None
            
        # 2. 혹시 모를 좀비 프로세스(llama-server.exe)를 대비해 taskkill 강제 수행
        import subprocess
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", "llama-server.exe"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=0x08000000, # CREATE_NO_WINDOW
                timeout=2
            )
            print("[Llama-Server] 백그라운드 서버 프로세스 강제 소거 완료.")
        except Exception:
            pass

    def on_model_select(self, selected_val):
        """모델 선택 변경 시 다운로드 버튼 상태 업데이트 및 설정 보존"""
        # 젬마의 경우에도 디바이스 선택(CPU/CUDA)을 활성화하여 사용자가 VRAM OOM 시 CPU 모드로 우회할 수 있도록 허용
        self.combo_device.configure(state="normal")
            
        self.btn_download.configure(command=self.download_selected_model)
        if "(설치됨)" in selected_val:
            self.btn_download.configure(state="disabled", text="선택 모델 설치됨", fg_color="gray", hover_color="gray")
        else:
            self.btn_download.configure(state="normal", text="선택 모델 다운로드", fg_color="#1F6AA5", hover_color="#144870")
            
        # 선택한 모델명 설정 파일에 보존 (예: Gemma 4 E2B 등)
        model_name = selected_val.split(" (")[0]
        self.save_config(model_name=model_name)

    def update_model_combobox_list(self):
        """로컬 캐시 및 models 폴더를 검사하여 모델 목록의 다운로드 상태(설치됨/미설치)를 동적으로 갱신"""
        try:
            from huggingface_hub import scan_cache_dir
            cached_repos = [repo.repo_id for repo in scan_cache_dir().repos]
        except Exception:
            cached_repos = []
            
        combo_values = []
        for model in ["tiny", "base", "small", "medium", "large-v3"]:
            repo_id = f"Systran/faster-whisper-{model}"
            if repo_id in cached_repos:
                combo_values.append(f"{model} (설치됨)")
            else:
                combo_values.append(f"{model} (미설치)")
        
        # Gemma 4 E2B 및 E4B 모델 감지
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        
        # E2B 체크
        e2b_model = os.path.join(models_dir, "gemma-4-E2B-it-Q4_K_M.gguf")
        e2b_proj = os.path.join(models_dir, "mmproj-google_gemma-4-E2B-it-f16.gguf")
        if os.path.exists(e2b_model) and os.path.exists(e2b_proj):
            combo_values.append("Gemma 4 E2B (설치됨)")
        else:
            combo_values.append("Gemma 4 E2B (미설치)")
            
        # E4B 체크
        e4b_model = os.path.join(models_dir, "gemma-4-E4B-it-Q4_K_M.gguf")
        e4b_proj = os.path.join(models_dir, "mmproj-google_gemma-4-E4B-it-f16.gguf")
        if os.path.exists(e4b_model) and os.path.exists(e4b_proj):
            combo_values.append("Gemma 4 E4B (설치됨)")
        else:
            combo_values.append("Gemma 4 E4B (미설치)")
                
        self.combo_model.configure(values=combo_values)
        
        # 현재 선택된 모델 값의 접두사에 맞춰 값 설정 보존
        current_val = self.combo_model.get()
        current_selection = "base"
        if current_val:
            if "Gemma 4 E2B" in current_val:
                current_selection = "Gemma 4 E2B"
            elif "Gemma 4 E4B" in current_val:
                current_selection = "Gemma 4 E4B"
            else:
                current_selection = current_val.split()[0]
                
        for val in combo_values:
            if val.startswith(current_selection):
                self.combo_model.set(val)
                # 다운로드 버튼 상태 동기화
                self.on_model_select(val)
                break

    def download_selected_model(self):
        """[선택 모델 다운로드] 버튼 클릭 시 백그라운드 스레드에서 모델 다운로드 수행"""
        model_selection = self.combo_model.get()
        model_name = model_selection.split()[0]
        
        if "(설치됨)" in model_selection:
            return

        # UI 요소 비활성화
        self.set_ui_state("disabled")
        self.btn_download.configure(state="disabled", text="다운로드 중...")
        
        # 프로그레스 바 작동
        self.progressbar.configure(mode="determinate")
        self.progressbar.set(0.0)
        
        self.lbl_status.configure(text=f"상태: {model_name} 모델 다운로드 준비 중...", text_color=("#1D4ED8", "#3B82F6"))
        
        # 백그라운드 스레드에서 다운로드 구동
        threading.Thread(
            target=self.worker_download_model,
            args=(model_name,),
            daemon=True
        ).start()

    def worker_download_model(self, model_name):
        """백그라운드 스레드에서 huggingface_hub snapshot_download 혹은 hf_hub_download 실행"""
        try:
            # tqdm 클래스에 큐 참조 주입
            GUIProgressTqdm.queue_ref = self.msg_queue
            
            # Gemma 모델인지 확인
            if "gemma" in model_name.lower():
                from huggingface_hub import hf_hub_download
                
                # models 디렉토리 확인 및 생성
                models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
                os.makedirs(models_dir, exist_ok=True)
                
                if "e2b" in model_name.lower():
                    repo_id = "bartowski/google_gemma-4-E2B-it-GGUF"
                    gguf_filename = "gemma-4-E2B-it-Q4_K_M.gguf"
                    mmproj_filename = "mmproj-google_gemma-4-E2B-it-f16.gguf"
                elif "e4b" in model_name.lower():
                    repo_id = "bartowski/google_gemma-4-E4B-it-GGUF"
                    gguf_filename = "gemma-4-E4B-it-Q4_K_M.gguf"
                    mmproj_filename = "mmproj-google_gemma-4-E4B-it-f16.gguf"
                else:
                    raise ValueError(f"지원하지 않는 Gemma 모델 타입입니다: {model_name}")
                
                # 1. GGUF 다운로드 (75% 비중)
                GUIProgressTqdm.progress_offset = 0.0
                GUIProgressTqdm.progress_scale = 0.75
                self.msg_queue.put(("status", f"상태: {model_name} GGUF 모델 다운로드 중..."))
                
                hf_hub_download(
                    repo_id=repo_id,
                    filename=gguf_filename,
                    local_dir=models_dir,
                    tqdm_class=GUIProgressTqdm,
                    local_files_only=False
                )
                
                # 2. mmproj 다운로드 (25% 비중)
                GUIProgressTqdm.progress_offset = 75.0
                GUIProgressTqdm.progress_scale = 0.25
                self.msg_queue.put(("status", f"상태: {model_name} mmproj 프로젝터 다운로드 중..."))
                
                hf_hub_download(
                    repo_id=repo_id,
                    filename=mmproj_filename,
                    local_dir=models_dir,
                    tqdm_class=GUIProgressTqdm,
                    local_files_only=False
                )
            else:
                from huggingface_hub import snapshot_download
                repo_id = f"Systran/faster-whisper-{model_name}"
                GUIProgressTqdm.progress_offset = 0.0
                GUIProgressTqdm.progress_scale = 1.0
                snapshot_download(
                    repo_id=repo_id,
                    tqdm_class=GUIProgressTqdm,
                    local_files_only=False
                )
            
            self.msg_queue.put(("dl_success", model_name))
        except Exception as e:
            self.msg_queue.put(("dl_error", str(e)))

    def create_center_frame(self):
        """중앙 프레임: 실행 및 상태 영역 (Action & Status Frame)"""
        self.center_frame = ctk.CTkFrame(self)
        self.center_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.center_frame.grid_columnconfigure(0, weight=2)
        self.center_frame.grid_columnconfigure(1, weight=1)

        # 1. 실행 버튼 (시각적으로 강조)
        self.btn_start = ctk.CTkButton(
            self.center_frame, 
            text="음성 변환 시작", 
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40,
            command=self.start_transcription
        )
        self.btn_start.grid(row=0, column=0, padx=(20, 5), pady=(15, 10), sticky="ew")

        # 2. 중단 버튼 (초기 비활성화)
        self.btn_cancel = ctk.CTkButton(
            self.center_frame,
            text="변환 중단 (Stop)",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40,
            fg_color="#A83232",      # 차분한 크림슨 레드 계열
            hover_color="#822020",
            state="disabled",
            command=self.cancel_transcription
        )
        self.btn_cancel.grid(row=0, column=1, padx=(5, 20), pady=(15, 10), sticky="ew")

        # 3. 상태 표시 섹션
        self.lbl_status = ctk.CTkLabel(
            self.center_frame, 
            text="상태: 대기 중", 
            font=ctk.CTkFont(size=13), 
            text_color="gray"
        )
        self.lbl_status.grid(row=1, column=0, columnspan=2, padx=20, pady=5)

        # 4. 프로그레스 바
        self.progressbar = ctk.CTkProgressBar(self.center_frame)
        self.progressbar.grid(row=2, column=0, columnspan=2, padx=20, pady=(5, 15), sticky="ew")
        self.progressbar.set(0)

    def create_bottom_frame(self):
        """하단 프레임: 결과 출력 및 저장 영역 (Output Frame)"""
        self.bottom_frame = ctk.CTkFrame(self)
        self.bottom_frame.grid(row=2, column=0, padx=20, pady=(10, 20), sticky="nsew")

        self.bottom_frame.grid_rowconfigure(0, weight=1)
        self.bottom_frame.grid_columnconfigure(0, weight=1)

        # 결과 텍스트 박스 (창 크기 조절 시 유동적으로 확장)
        self.textbox = ctk.CTkTextbox(self.bottom_frame, wrap="word")
        self.textbox.grid(row=0, column=0, padx=15, pady=(15, 5), sticky="nsew")
        self.textbox.insert("0.0", "음성 변환된 결과 텍스트가 여기에 표시됩니다.")

        # 저장 영역 버튼 프레임 (체크박스와 버튼 수평 배치용)
        self.save_frame = ctk.CTkFrame(self.bottom_frame, fg_color="transparent")
        self.save_frame.grid(row=1, column=0, padx=15, pady=(5, 15), sticky="e")
        
        # 자동 저장 체크박스
        self.var_autosave = ctk.BooleanVar(value=self.user_autosave_state)
        self.chk_autosave = ctk.CTkCheckBox(
            self.save_frame, 
            text="완료 시 자동 저장", 
            variable=self.var_autosave,
            command=self.on_autosave_toggle
        )
        self.chk_autosave.pack(side="left", padx=(0, 15))
        
        # 저장 버튼 (TXT 파일로 저장)
        self.btn_save = ctk.CTkButton(
            self.save_frame, 
            text="TXT 파일로 저장", 
            command=self.save_transcription_to_file
        )
        self.btn_save.pack(side="left")

    def on_autosave_toggle(self):
        """사용자가 체크박스를 수동으로 토글할 때의 동작 기록"""
        self.user_autosave_state = self.var_autosave.get()
        self.save_config(auto_save=self.user_autosave_state)
        print(f"[자동 저장 설정 변경] 사용자 설정: {self.user_autosave_state}")

    def select_file(self):
        """[MP3 파일 선택] 버튼 클릭 시 파일 탐색기 연결 (복수 선택 지원)"""
        file_paths = filedialog.askopenfilenames(
            title="오디오 파일 선택 (복수 선택 가능)",
            filetypes=[
                ("오디오 파일", "*.mp3 *.wav *.m4a *.flac *.wma"),
                ("모든 파일", "*.*")
            ]
        )
        if file_paths:
            self.selected_file_paths = list(file_paths)
            total_files = len(self.selected_file_paths)
            if total_files == 1:
                filename = os.path.basename(self.selected_file_paths[0])
                self.lbl_file_path.configure(text=f"선택된 파일: {filename}")
                # 3. 한 파일만 열면 원래 여러 파일 열기 전 상태(user_autosave_state)로 되돌아감
                self.var_autosave.set(self.user_autosave_state)
            else:
                self.lbl_file_path.configure(text=f"선택된 파일: {total_files}개의 파일 선택됨")
                # 2. 여러 파일들 열면 저절로 체크박스에 체크
                self.var_autosave.set(True)
            self.lbl_status.configure(text="상태: 대기 중", text_color="gray")
            print(f"[파일 선택 성공] {total_files}개 파일 수신 완료")

    def start_transcription(self):
        """[변환 시작] 버튼 클릭 시 백그라운드 스레드에서 음성 변환 구동 (배치 처리 대응)"""
        if not self.selected_file_paths:
            self.lbl_status.configure(text="상태: 오디오 파일을 먼저 선택해 주세요!", text_color="red")
            return

        model_selection = self.combo_model.get()
        if "(미설치)" in model_selection:
            self.lbl_status.configure(
                text="상태: 먼저 우측 상단의 [선택 모델 다운로드] 버튼을 눌러 설치해 주세요!", 
                text_color="red"
            )
            return

        # 중단 플래그 초기화 및 시작 시간 기록
        self.cancel_event.clear()
        self.transcription_start_time = time.time()

        # UI 요소 비활성화 및 중단 버튼 활성화
        self.set_ui_state("disabled")
        
        # 프로그레스 바 작동 (Determinate 고정 모드 및 리셋)
        self.progressbar.configure(mode="determinate")
        self.progressbar.set(0.0)
        
        self.lbl_status.configure(text="상태: 작업 준비 중...", text_color=("#1D4ED8", "#3B82F6"))
        self.textbox.delete("0.0", "end")
        self.textbox.insert("0.0", "음성 인식 엔진을 준비하는 중입니다...")

        # 스레드 파라미터 획득
        model_size = model_selection
        device_input = self.combo_device.get()
        device = "cuda" if device_input.upper() == "CUDA" else "cpu"
        file_paths = self.selected_file_paths

        # 백그라운드 워커 스레드 시작
        threading.Thread(
            target=self.worker_transcribe,
            args=(file_paths, model_size, device, self.var_autosave.get()),
            daemon=True
        ).start()

    def cancel_transcription(self):
        """음성 변환 작업을 중단하도록 신호 전달"""
        self.cancel_event.set()
        self.btn_cancel.configure(state="disabled")
        self.lbl_status.configure(text="상태: 작업 중단 요청 중...", text_color="red")

    def worker_transcribe(self, file_paths, model_size, device, autosave_enabled):
        """백그라운드 스레드에서 복수 파일에 대해 순차적으로 Whisper 혹은 Gemma 로컬 API 추론 작업 실행 및 자동 저장"""
        is_gemma = False
        try:
            total_files = len(file_paths)
            model_key = model_size.split(" (")[0] # 예: "Gemma 4 E2B", "base" 등
            is_gemma = "gemma" in model_key.lower()
            
            # 1. 모델 준비
            if is_gemma:
                self.msg_queue.put(("status", "상태: 백그라운드 Llama-Server 기동 중..."))
                
                # 기존 로드된 WhisperModel과 segments 참조가 있다면 해제해서 메모리 비움
                if self.active_segments is not None:
                    try: self.active_segments = None
                    except Exception: pass
                if self.active_model is not None:
                    try:
                        del self.active_model
                        self.active_model = None
                    except Exception: pass
                
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                
                # Llama-Server 백그라운드 기동 (사용자가 지정한 디바이스 넘겨줌)
                success = self.start_llama_server(model_key, device=device)
                if not success:
                    return
            else:
                self.msg_queue.put(("status", "상태: 모델 가중치 로딩 중... (최초 실행 시 시간 소요)"))
                
                # 기존 로드된 WhisperModel과 segments 참조가 있다면 해제
                if self.active_segments is not None:
                    try: self.active_segments = None
                    except Exception: pass
                if self.active_model is not None:
                    try:
                        del self.active_model
                        self.active_model = None
                    except Exception: pass
                
                # 백그라운드에 구동 중인 llama-server.exe가 있을 수 있으므로 정리하여 VRAM 확보
                self.stop_llama_server()
                
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                
                # 디바이스별 연산 정밀도(Quantization) 최적화 설정
                compute_type = "float16" if device == "cuda" else "int8"
                
                # WhisperModel 초기화 및 인스턴스 변수에 영구 보존
                whisper_model_name = model_key
                try:
                    self.active_model = WhisperModel(whisper_model_name, device=device, compute_type=compute_type)
                except Exception as e_load:
                    self.active_model = None
                    self.msg_queue.put(("error", f"Whisper 음성 변환 엔진 로드 실패\n\n원인: {str(e_load)}\n\n해결 방법: 선택하신 모델 크기가 하드웨어 스펙에 부합하는지 확인하고, GPU 메모리 부족(OOM)인 경우 연산 장치를 CPU로 변경하거나 더 가벼운 모델을 사용해 주세요."))
                    return
                model = self.active_model

            import faster_whisper
            import numpy as np
            import io
            import wave
            import requests
            import base64
            import json
            import re
            
            # 파일별 순차 처리 시작
            for idx, file_path in enumerate(file_paths):
                # 루프 시작 시 중단 요청 확인
                if self.cancel_event.is_set():
                    self.msg_queue.put(("cancelled", None))
                    return
                
                filename = os.path.basename(file_path)
                file_seq_info = (idx + 1, total_files, filename)
                
                # 2. 파일 변환 상태 전송
                self.msg_queue.put(("file_start", file_seq_info))
                
                # 파일명에서 시작 시간 파싱
                start_time_dt = self.parse_start_time_from_filename(filename)
                if start_time_dt:
                    print(f"[{filename}] 파일명 파싱 성공! 기준 시간: {start_time_dt}")
                
                print("\n" + "="*50)
                if is_gemma:
                    print(f"[{idx+1}/{total_files}] [실시간 Gemma 인식 - {filename}]")
                else:
                    print(f"[{idx+1}/{total_files}] [실시간 Whisper 인식 - {filename}]")
                print("="*50)
                
                # 16kHz mono float32 numpy array로 오디오 디코딩
                audio_array = faster_whisper.decode_audio(file_path, sampling_rate=16000)
                total_samples = len(audio_array)
                total_duration = total_samples / 16000.0
                
                if total_samples == 0:
                    continue
                    
                full_text = []
                
                # 무음 구간 기반의 지능형 슬라이싱 포인트 계산
                target_chunk_len = 30
                sampling_rate = 16000
                chunk_samples = target_chunk_len * sampling_rate
                search_window = 6 # target 기준 좌우 3초씩 총 6초 범위 탐색
                search_samples = search_window * sampling_rate
                
                slice_points = [0]
                curr_idx = 0
                
                while curr_idx + chunk_samples < total_samples:
                    target_idx = curr_idx + chunk_samples
                    start_search = max(target_idx - search_samples // 2, curr_idx + sampling_rate)
                    end_search = min(target_idx + search_samples // 2, total_samples - sampling_rate)
                    
                    if start_search >= end_search:
                        slice_points.append(target_idx)
                        curr_idx = target_idx
                        continue
                        
                    # 100ms 단위 프레임의 RMS 에너지 비교
                    frame_size = int(sampling_rate * 0.1)
                    best_energy = float('inf')
                    best_idx = target_idx
                    
                    for idx_s in range(start_search, end_search - frame_size, frame_size):
                        frame = audio_array[idx_s : idx_s + frame_size]
                        energy = np.sqrt(np.mean(frame ** 2))
                        if energy < best_energy:
                            best_energy = energy
                            best_idx = idx_s + frame_size // 2
                            
                    slice_points.append(best_idx)
                    curr_idx = best_idx
                    
                slice_points.append(total_samples)
                
                # 지능형 무음 슬라이싱 목록을 기반으로 전송 루프 수행
                for s_i in range(len(slice_points) - 1):
                    if self.cancel_event.is_set():
                        break
                        
                    start_idx = slice_points[s_i]
                    end_idx = slice_points[s_i + 1]
                    audio_chunk = audio_array[start_idx:end_idx]
                    
                    # 현재 변환 중인 오디오의 초 정보 계산
                    sec_start = start_idx // 16000
                    sec_end = end_idx // 16000
                    
                    # 0.5초 미만의 너무 짧은 구간은 생략
                    if len(audio_chunk) < 16000 * 0.5:
                        continue
                    
                    # 무음 구간 사전 탐지 (VAD)
                    chunk_rms = np.sqrt(np.mean(audio_chunk ** 2))
                    if chunk_rms < 0.005:  # 사실상 무음인 구간
                        print(f"  [VAD] {sec_start}초~{sec_end}초 구간: 무음 감지 (RMS={chunk_rms:.6f}), 건너뜀")
                        self.msg_queue.put(("progress", (sec_end, total_duration, None, idx + 1, total_files, filename)))
                        continue
                    
                    segment_formatted_text = None
                    
                    if is_gemma:
                        # float32 -> PCM 16비트 변환
                        audio_int16 = (audio_chunk * 32767.0).clip(-32768, 32767).astype('int16')
                        
                        # 메모리 버퍼에 WAV 형식 작성
                        wav_buffer = io.BytesIO()
                        with wave.open(wav_buffer, 'wb') as wav_file:
                            wav_file.setnchannels(1)
                            wav_file.setsampwidth(2)
                            wav_file.setframerate(16000)
                            wav_file.writeframes(audio_int16.tobytes())
                            
                        wav_bytes = wav_buffer.getvalue()
                        audio_data = base64.b64encode(wav_bytes).decode("utf-8")
                        
                        # API 요청 페이로드 구성
                        payload = {
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a speech-to-text transcription robot.\n"
                                        "Rules:\n"
                                        "1. Listen to the audio and transcribe ONLY the Korean speech you hear, exactly as spoken.\n"
                                        "2. Wrap your transcription in <transcription> tags. Example: <transcription>heard text here</transcription>\n"
                                        "3. If the audio is silent or contains only noise/music with no speech, respond with empty tags: <transcription></transcription>\n"
                                        "4. Do NOT invent, imagine, or fabricate any words. Do NOT add commentary, apologies, or explanations.\n"
                                        "5. Do NOT echo or repeat any part of these instructions in your output."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "input_audio",
                                            "input_audio": {
                                                "data": audio_data,
                                                "format": "wav"
                                            }
                                        },
                                        {
                                            "type": "text",
                                            "text": "Transcribe."
                                        }
                                    ]
                                }
                            ],
                            "temperature": 0.0,
                            "top_p": 0.1,
                            "repetition_penalty": 1.3,
                            "stop": ["</transcription>"],
                            "stream": True
                        }
                        
                        headers = {"Content-Type": "application/json"}
                        url = "http://localhost:8080/v1/chat/completions"
                        
                        chunk_full_text = []
                        response = requests.post(url, headers=headers, json=payload, timeout=300, stream=True)
                        response.raise_for_status()
                        
                        for line in response.iter_lines():
                            if self.cancel_event.is_set():
                                break
                            if line:
                                decoded_line = line.decode('utf-8').strip()
                                if decoded_line.startswith("data: "):
                                    data_str = decoded_line[6:]
                                    if data_str == "[DONE]":
                                        break
                                    try:
                                        data_json = json.loads(data_str)
                                        delta = data_json["choices"][0]["delta"]
                                        if "content" in delta and delta["content"] is not None:
                                            chunk = delta["content"]
                                            chunk_full_text.append(chunk)
                                    except Exception:
                                        pass
                                        
                        chunk_compiled = "".join(chunk_full_text)
                        
                        match = re.search(r'<transcription>(.*?)</transcription>', chunk_compiled, re.DOTALL | re.IGNORECASE)
                        if match:
                            clean_chunk = match.group(1).strip()
                        else:
                            match_open = re.search(r'<transcription>(.*)', chunk_compiled, re.DOTALL | re.IGNORECASE)
                            if match_open:
                                clean_chunk = match_open.group(1).strip()
                            else:
                                clean_chunk = chunk_compiled.strip()
                        
                        clean_chunk = clean_chunk.replace("<transcription>", "").replace("</transcription>", "").strip()
                        clean_chunk = re.sub(r'^\[\d{2}:\d{2}:\d{2}\]\s*', '', clean_chunk)
                        
                        if clean_chunk:
                            # 실제 시각 또는 상대 시각 타임스탬프 계산
                            formatted_time = self.format_actual_timestamp(start_time_dt, sec_start)
                            segment_formatted_text = f"{formatted_time} {clean_chunk}"
                    else:
                        # Whisper 인 경우: 슬라이싱된 오디오 청크를 직접 model.transcribe로 변환
                        # WhisperModel.transcribe는 beam_size=5, language="ko"를 지정
                        segments, info = model.transcribe(audio_chunk, beam_size=5, language="ko")
                        self.active_segments = segments
                        
                        chunk_texts = []
                        for segment in segments:
                            if self.cancel_event.is_set():
                                break
                            chunk_texts.append(segment.text.strip())
                        
                        clean_chunk = " ".join([t for t in chunk_texts if t]).strip()
                        if clean_chunk:
                            # 실제 시각 또는 상대 시각 타임스탬프 계산
                            formatted_time = self.format_actual_timestamp(start_time_dt, sec_start)
                            segment_formatted_text = f"{formatted_time} {clean_chunk}"
                    
                    if segment_formatted_text:
                        full_text.append(segment_formatted_text)
                        print(f"{filename} [{sec_start}s -> {sec_end}s]: {segment_formatted_text}")
                        # 진행률 정보 전송 (end 위치, 전체 시간, 포맷팅된 텍스트 세그먼트, 파일 시퀀스 정보)
                        self.msg_queue.put(("progress", (sec_end, total_duration, segment_formatted_text, idx + 1, total_files, filename)))
                    else:
                        # 텍스트가 없더라도 진행 바는 갱신
                        self.msg_queue.put(("progress", (sec_end, total_duration, None, idx + 1, total_files, filename)))
                
                print("="*50 + "\n")
                
                # 해당 파일 변환 완료 및 자동 저장 수행 (줄바꿈 구분으로 가독성 극대화)
                file_text = "\n".join(full_text)
                
                # 자동 저장 수행 (체크박스가 활성화된 경우에만)
                if autosave_enabled:
                    base_path = os.path.splitext(file_path)[0]
                    txt_path = base_path + ".txt"
                    counter = 1
                    while os.path.exists(txt_path):
                        txt_path = f"{base_path}_{counter}.txt"
                        counter += 1
                    try:
                        with open(txt_path, "w", encoding="utf-8") as f:
                            f.write(file_text)
                        print(f"[자동 저장 완료] {txt_path}")
                        self.msg_queue.put(("file_success", (idx + 1, total_files, filename, txt_path, file_text, total_duration)))
                    except Exception as e_save:
                        # 저장 중 에러가 발생해도 멈추지 않고 에러 로그만 큐에 전송 후 다음 파일 진행
                        print(f"[자동 저장 실패] {str(e_save)}")
                        self.msg_queue.put(("file_success", (idx + 1, total_files, filename, f"저장 실패 ({str(e_save)})", file_text, total_duration)))
                else:
                    # 자동 저장이 꺼져 있다면 '미저장' 상태로 처리
                    self.msg_queue.put(("file_success", (idx + 1, total_files, filename, "미저장", file_text, total_duration)))
            
            # 모든 파일 완료 시 성공 메시지 전송
            self.msg_queue.put(("batch_success", (total_files,)))
            
        except Exception as e:
            # Gemma 사용 중 오류 발생시 백그라운드 서버 안전하게 소거하여 VRAM 회수
            if is_gemma:
                self.stop_llama_server()
            # 예외 에러 전달
            self.msg_queue.put(("error", str(e)))

    def poll_queue(self):
        """메인 스레드에서 주기적으로(100ms) 백그라운드 스레드의 작업 상태를 확인하여 안전하게 UI 업데이트"""
        try:
            while not self.msg_queue.empty():
                msg_type, msg_val = self.msg_queue.get_nowait()
                
                if msg_type == "status":
                    self.lbl_status.configure(text=msg_val, text_color=("#1D4ED8", "#3B82F6"))
                    
                elif msg_type == "gemma_chunk":
                    self.textbox.insert("end", msg_val)
                    self.textbox.see("end")
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(0.5)
                    self.lbl_status.configure(text="상태: 외부 모델 실시간 변환 중...", text_color=("#1D4ED8", "#3B82F6"))
                    
                elif msg_type == "file_start":
                    idx, total, filename = msg_val
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(0.0)
                    self.lbl_status.configure(
                        text=f"상태: [{idx}/{total}] {filename} 변환 시작...", 
                        text_color=("#1D4ED8", "#3B82F6")
                    )
                    # 개별 파일별 시작 시간 기록 (실시간 속도 측정용)
                    self.file_start_time = time.time()
                    
                    # 첫 번째 파일이면 기존 텍스트박스 도움말 삭제 후 삽입, 그 외에는 누적
                    current_box_text = self.textbox.get("0.0", "end-1c").strip()
                    if idx == 1 or current_box_text.startswith("음성 인식 엔진을 준비하는") or current_box_text.startswith("음성 변환된 결과"):
                        self.textbox.delete("0.0", "end")
                        self.textbox.insert("end", f"=== [{idx}/{total}] {filename} 변환 결과 ===\n\n")
                    else:
                        self.textbox.insert("end", f"\n\n=== [{idx}/{total}] {filename} 변환 결과 ===\n\n")
                    self.textbox.see("end")

                elif msg_type == "progress":
                    # 복수 파일 지원용으로 들어온 파라미터 개수 확인
                    if len(msg_val) == 6:
                        curr_time, total_time, text_segment, file_idx, total_files, filename = msg_val
                    else:
                        # 하위 호환용 예외 처리
                        curr_time, total_time, text_segment = msg_val
                        file_idx, total_files, filename = 1, 1, "오디오 파일"
                    
                    # 항상 determinate 모드 상태로 프로그레스바 수치 업데이트 (안정적으로 컬러가 채워짐)
                    self.progressbar.configure(mode="determinate")
                    progress_ratio = min(curr_time / total_time, 1.0) if total_time > 0 else 0.0
                    self.progressbar.set(progress_ratio)
                    
                    # 실시간 배속(Speed multiplier) 연산: 음성 진행 구간(초) / 실제 소요 시간(초)
                    elapsed_time = time.time() - getattr(self, "file_start_time", self.transcription_start_time)
                    speed_multiplier = curr_time / elapsed_time if elapsed_time > 0 else 0.0
                    
                    # 남은 예상 시간(ETA) 계산: 남은 음성 재생 길이 / 실시간 연산 배속
                    remaining_audio = max(total_time - curr_time, 0.0)
                    if speed_multiplier > 0:
                        eta_seconds = remaining_audio / speed_multiplier
                    else:
                        eta_seconds = 0.0
                    
                    # 남은 시간 포맷팅
                    eta_seconds = int(round(eta_seconds))
                    if eta_seconds <= 0:
                        eta_str = "계산 중..."
                    elif eta_seconds < 60:
                        eta_str = f"약 {eta_seconds}초"
                    else:
                        h_eta, remainder_eta = divmod(eta_seconds, 3600)
                        m_eta, s_eta = divmod(remainder_eta, 60)
                        if h_eta > 0:
                            eta_str = f"약 {h_eta}시간 {m_eta}분 {s_eta}초"
                        else:
                            eta_str = f"약 {m_eta}분 {s_eta}초"
                    
                    percentage = progress_ratio * 100
                    self.lbl_status.configure(
                        text=f"상태: [{file_idx}/{total_files}] {filename} 변환 중...\n({curr_time:.1f}초 / {total_time:.1f}초, {percentage:.1f}%, {speed_multiplier:.1f}배속, 남은 시간: {eta_str})",
                        text_color=("#1D4ED8", "#3B82F6")
                    )
                    
                    # 텍스트 박스에 실시간 세그먼트 누적 및 스크롤 자동 이동 (개행 문자 추가로 한 행씩 출력)
                    if text_segment is not None:
                        self.textbox.insert("end", text_segment + "\n")
                        self.textbox.see("end")
                    
                elif msg_type == "file_success":
                    idx, total, filename, txt_path, file_text, total_duration = msg_val
                    # 해당 파일 변환 최종 저장 알림 텍스트 박스 추가
                    if txt_path == "미저장":
                        self.textbox.insert("end", f"\n[{filename} 변환 완료 - 미저장 상태]")
                    else:
                        self.textbox.insert("end", f"\n[저장 완료 -> {os.path.basename(txt_path)}]")
                    self.textbox.see("end")

                elif msg_type == "batch_success":
                    total_files, = msg_val
                    self.progressbar.stop()
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(1.0)
                    
                    # 총 소요 시간 계산
                    elapsed_time = time.time() - self.transcription_start_time
                    if self.var_autosave.get():
                        status_msg = f"상태: 일괄 변환 완료! (총 {total_files}개 파일 자동 저장 완료, 소요 시간: {elapsed_time:.1f}초)"
                    else:
                        status_msg = f"상태: 일괄 변환 완료! (총 {total_files}개 파일 변환 완료, 소요 시간: {elapsed_time:.1f}초)"
                    self.lbl_status.configure(
                        text=status_msg, 
                        text_color="green"
                    )
                    
                    self.set_ui_state("normal")
                    
                elif msg_type == "cancelled":
                    self.progressbar.stop()
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(0)
                    
                    self.lbl_status.configure(text="상태: 작업 중단됨", text_color="red")
                    
                    current_box_text = self.textbox.get("0.0", "end-1c").strip()
                    if current_box_text.startswith("음성 인식 엔진을 준비하는"):
                        self.textbox.delete("0.0", "end")
                        self.textbox.insert("0.0", "=== [음성 인식 변환 작업이 중단되었습니다] ===")
                    else:
                        self.textbox.insert("end", "\n\n=== [사용자 요청에 의해 일괄 변환 중단됨] ===")
                        
                    self.set_ui_state("normal")
                    
                elif msg_type == "error":
                    self.progressbar.stop()
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(0)
                    
                    self.lbl_status.configure(text="상태: 에러 발생!", text_color="red")
                    
                    error_msg = msg_val
                    user_friendly_msg = ""
                    if "ffmpeg" in error_msg.lower() or "avconv" in error_msg.lower():
                        user_friendly_msg = (
                            "에러 원인: FFmpeg 미설치\n\n"
                            "시스템에 FFmpeg가 설치되어 있지 않거나 환경 변수 PATH에 등록되지 않았습니다.\n"
                            "해결 방법: winget install Gyan.FFmpeg 명령어로 FFmpeg를 설치하거나 환경 변수를 확인해 주세요."
                        )
                    elif "out of memory" in error_msg.lower() or "cuda malloc" in error_msg.lower() or "oom" in error_msg.lower():
                        user_friendly_msg = (
                            "에러 원인: 그래픽 메모리(VRAM) 부족 (OOM)\n\n"
                            "선택하신 모델 크기가 기기 자원 대비 너무 큽니다.\n"
                            "해결 방법: 더 가벼운 모델 크기('tiny', 'base', 'small')를 선택해 다시 변환해 주세요."
                        )
                    elif "500" in error_msg and "server error" in error_msg.lower():
                        user_friendly_msg = (
                            "에러 원인: 외부 모델의 오디오 처리 실패 (500 Internal Server Error)\n\n"
                            "이 오류는 현재 llama-server에 로드된 GGUF 모델이 오디오를 해석할 수 없는 일반 텍스트 모델이거나, "
                            "오디오 해석에 필수적인 멀티모달 프로젝터(mmproj) 파일 없이 구동되었을 때 발생합니다.\n\n"
                            "해결 방법:\n"
                            "1. 외부 모델(llama.cpp)을 사용할 경우, 반드시 모델 선택 창에서 해당 GGUF 모델에 부합하는 mmproj 프로젝터 파일(예: mmproj-*.gguf)을 함께 연동하여 구동해야 오디오 음성인식이 가능합니다.\n"
                            "2. 프로젝터가 따로 없는 일반 텍스트용 GGUF 모델은 음성을 해석할 수 없습니다.\n"
                            "3. 또는 간편하게 일반 음성인식 전용인 Whisper 모델(tiny, base, small, large 등)을 드롭다운에서 선택하여 즉시 변환해 보세요."
                        )
                    elif "10061" in error_msg or "connection refused" in error_msg.lower() or "failed to establish a new connection" in error_msg.lower():
                        user_friendly_msg = (
                            "에러 원인: 외부 모델 서버 연결 실패 (WinError 10061 - Connection Refused)\n\n"
                            "이 오류는 외부 모델 서버(llama-server.exe)가 실행 직후 즉시 비정상 종료(크래시)되었거나, "
                            "포트가 차단되어 통신이 거부되었을 때 발생합니다.\n\n"
                            "해결 방법:\n"
                            "1. 같이 열린 검은색 Llama-Server 콘솔 창을 확인해 주세요!\n"
                            "   (서버 기동 도중 크래시가 났더라도 창이 바로 닫히지 않고 열려 있으므로, 어떤 오류 코드로 죽었는지 상세 에러 로그를 직접 확인하실 수 있습니다.)\n"
                            "2. 보통 선택하신 GGUF 모델의 아키텍처와 mmproj 프로젝터 파일의 아키텍처 규격이 서로 맞지 않거나, VRAM이 한계에 도달해 서버가 즉시 튕겼을 가능성이 높습니다.\n"
                            "3. 또는 간편하게 일반 음성인식 전용인 Whisper 모델(tiny, base, small, large 등)을 드롭다운에서 선택하여 바로 안정적으로 변환해 보세요."
                        )
                    else:
                        user_friendly_msg = f"상세 에러 내용:\n{error_msg}"
                        
                    self.textbox.delete("0.0", "end")
                    self.textbox.insert("0.0", f"=== [음성 변환 중 에러 발생] ===\n\n{user_friendly_msg}")
                    
                    self.set_ui_state("normal")

                # ==========================================
                # [모델 다운로드 관련 이벤트 처리 추가]
                # ==========================================
                elif msg_type == "dl_start":
                    self.progressbar.configure(mode="determinate")
                    self.progressbar.set(0.0)
                    self.lbl_status.configure(text=f"상태: 모델 가중치 파일 다운로드 시작...", text_color=("#1D4ED8", "#3B82F6"))
                    
                elif msg_type == "dl_progress":
                    pct = msg_val
                    self.progressbar.set(pct / 100.0)
                    self.lbl_status.configure(text=f"상태: 모델 다운로드 진행 중... ({pct:.1f}%)", text_color=("#1D4ED8", "#3B82F6"))
                    
                elif msg_type == "dl_close":
                    self.progressbar.set(1.0)
                    
                elif msg_type == "dl_success":
                    self.progressbar.set(1.0)
                    self.lbl_status.configure(text=f"상태: {msg_val} 모델 다운로드 및 설치 완료!", text_color="green")
                    
                    # 로컬 캐시 갱신 및 UI 상태 정상화
                    self.update_model_combobox_list()
                    self.set_ui_state("normal")
                    
                elif msg_type == "dl_error":
                    self.progressbar.set(0.0)
                    self.lbl_status.configure(text="상태: 다운로드 에러 발생!", text_color="red")
                    self.textbox.delete("0.0", "end")
                    self.textbox.insert("0.0", f"=== [모델 다운로드 중 에러 발생] ===\n\n상세 에러 내용:\n{msg_val}")
                    
                    self.update_model_combobox_list()
                    self.set_ui_state("normal")
                    
        except queue.Empty:
            pass
        finally:
            # 100ms마다 재호출하는 루프 유지
            self.after(100, self.poll_queue)

    def set_ui_state(self, state):
        """UI 컴포넌트들의 활성화/비활성화 상태를 한 번에 조절"""
        self.btn_select_file.configure(state=state)
        self.combo_model.configure(state=state)
        self.combo_device.configure(state=state)
        self.combo_theme.configure(state=state)
        self.btn_save.configure(state=state)
        
        # 모델 상태에 맞춰 다운로드 버튼도 활성/비활성 조율
        if state == "disabled":
            self.btn_download.configure(state="disabled")
            self.btn_start.configure(state="disabled")
            self.btn_cancel.configure(state="normal")
        else:
            # 상태가 정상 복구되면 현재 콤보박스 모델 상태에 맞추어 다운로드 버튼 복귀
            self.btn_cancel.configure(state="disabled")
            self.btn_start.configure(state="normal")
            self.update_model_combobox_list()
            
            # 3. 여러 파일 완료되면 다시 체크 상태를 이전 수동 상태(user_autosave_state)로 자동 복원
            if hasattr(self, 'user_autosave_state'):
                self.var_autosave.set(self.user_autosave_state)

    def save_transcription_to_file(self):
        """텍스트 박스의 내용을 바탕으로 시스템에 .txt 파일로 저장하는 다이얼로그 연동"""
        text_content = self.textbox.get("0.0", "end-1c").strip()
        
        # 비어 있거나 기본 도움말 메시지인 경우 저장 금지
        if not text_content or text_content.startswith("음성 변환된 결과 텍스트가"):
            self.lbl_status.configure(text="상태: 저장할 내용이 없습니다!", text_color="red")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="텍스트 파일로 저장",
            defaultextension=".txt",
            filetypes=[("텍스트 파일", "*.txt"), ("모든 파일", "*.*")]
        )
        
        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(text_content)
                self.lbl_status.configure(text="상태: TXT 파일 저장 완료!", text_color="green")
                print(f"[파일 저장 성공] 경로: {file_path}")
            except Exception as e:
                self.lbl_status.configure(text=f"상태: 저장 에러 발생!", text_color="red")
                self.textbox.delete("0.0", "end")
                self.textbox.insert("0.0", f"=== [파일 저장 중 에러 발생] ===\n\n상세 에러 내용:\n{str(e)}")

if __name__ == "__main__":
    app = STTWhisperApp()
    app.mainloop()
