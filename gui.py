import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import cv2

from source.db import load_database
from source.matcher import identify, identify_single, debug_identify
from source.modals import extract_fp_lbp, extract_face_lbp


class BiometricGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Multimodalny system biometryczny")
        self.geometry("1300x650")
        self.resizable(True, True)

        self.db = None
        self.current_user = None

        self.face_index = 0
        self.fp_index = 0

        self.face_image = None
        self.fp_image = None

        self._setup_style()
        self._build_ui()
        # self._bind_resize()

    # ================= STYL =================

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("SubHeader.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

    # ================= UI =================
    def _build_ui(self):
        self._build_header()
        self._build_content()

    # Header
    def _build_header(self):
        header = ttk.Frame(self, padding=(20, 15))
        header.pack(fill="x")
        ttk.Label(header, text="Projekt biometria",
                  style="Header.TLabel").pack(side="left")
        ttk.Button(header, text="Load DB",
                   style="Accent.TButton",
                   command=self.load_db).pack(side="right")
        ttk.Separator(self).pack(fill="x")

    # Content
    def _build_content(self):
        content = ttk.Frame(self, padding=15)
        content.pack(fill="both", expand=True)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=2)

        # ----- LEFT PANEL: lista użytkowników -----
        self.build_content_left(content)

        # ----- RIGHT PANEL: twarz + odcisk palca -----
        self.build_content_images(content)

    def build_content_left(self, parent):
        left = ttk.Frame(parent)
        # Text
        left.grid(row=0, column=0, sticky="ns", padx=(0, 15))
        left.rowconfigure(1, weight=10)
        self.user_label = ttk.Label(
            left, text="Użytkownicy (c: 0)", style="SubHeader.TLabel")

        self.user_label.pack(anchor="sw")
        self.user_list = tk.Listbox(left)
        self.user_list.pack(fill="y", expand=True, pady=(5, 5))
        self.user_list.bind("<<ListboxSelect>>", self.on_user_select)
        pass

    def build_content_images(self, parent):
        right = ttk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=0)

        # face
        face_frame = ttk.LabelFrame(right, text="Twarz", padding=10)
        face_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.face_image, self.face_text = self.build_image_content(
            face_frame, self.prev_face, self.next_face)

        # fps
        fp_frame = ttk.LabelFrame(right, text="Odcisk palca", padding=10)
        fp_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        self.fp_image, self.fp_text = self.build_image_content(
            fp_frame, self.prev_fp, self.next_fp)

        # TODO:
        btns = ttk.Frame(right)
        btns.grid(row=1, column=0, columnspan=2, pady=10)

        ttk.Button(btns, text="Pokaż cechy", style="Accent.TButton",
                   command=self.show_features).grid(row=0, column=0, padx=5)
        ttk.Button(btns, text="Testuj rozpoznawanie",
                   command=self.test_identification).grid(row=0, column=1, padx=5)
        ttk.Button(
            btns,
            text="Test rozpoznawania (zewn.)",
            command=self.open_test_window
        ).grid(row=0, column=2, padx=5)

    def build_image_content(self, frame, on_prev, on_next):
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        frame.rowconfigure(1, weight=0)
        frame.rowconfigure(2, weight=0)

        image = ttk.Label(frame, anchor="center")
        image.grid(row=0, column=0, sticky="nsew")

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=1, column=0, pady=5)

        ttk.Button(btn_frame, text="<", command=on_prev).grid(
            row=0, column=0, padx=5)
        ttk.Button(btn_frame, text=">", command=on_next).grid(
            row=0, column=1, padx=5)

        text = ttk.Label(frame, text="Próbka: 0 / 0")
        text.grid(row=2, column=0, pady=(5, 0))

        return image, text

    def open_test_window(self):
        if not self.db:
            messagebox.showwarning("Uwaga", "Najpierw załaduj bazę danych")
            return

        win = tk.Toplevel(self)
        win.title("Test rozpoznawania – próbka spoza bazy")
        win.geometry("1920x1080")

        win.columnconfigure(0, weight=2)
        win.columnconfigure(1, weight=1)
        win.rowconfigure(0, weight=1)

        # === LEWA STRONA: OBRAZY ===
        left = ttk.Frame(win, padding=10)
        left.grid(row=0, column=0, sticky="nsew")

        left.columnconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)
        left.rowconfigure(0, weight=1)

        # --- Twarz ---
        face_frame = ttk.LabelFrame(left, text="Twarz (próbka)", padding=10)
        face_frame.grid(row=0, column=0, sticky="nsew", padx=5)

        self._probe_face_label = ttk.Label(face_frame)
        self._probe_face_label.pack(expand=True, fill="both")

        self._probe_face_id_label = ttk.Label(
            face_frame, text="ID (twarz): -", font=("Segoe UI", 10, "bold")
        )
        self._probe_face_id_label.pack(pady=(5, 0))

        # --- Odcisk ---
        fp_frame = ttk.LabelFrame(
            left, text="Odcisk palca (próbka)", padding=10)
        fp_frame.grid(row=0, column=1, sticky="nsew", padx=5)

        self._probe_fp_label = ttk.Label(fp_frame)
        self._probe_fp_label.pack(expand=True, fill="both")

        self._probe_fp_id_label = ttk.Label(
            fp_frame, text="ID (odcisk): -", font=("Segoe UI", 10, "bold")
        )
        self._probe_fp_id_label.pack(pady=(5, 0))

        # === PRAWA STRONA: WYNIK ===
        right = ttk.Frame(win, padding=10)
        right.grid(row=0, column=1, sticky="nsew")

        self._probe_result_label = ttk.Label(
            right,
            text="Załaduj próbki i uruchom rozpoznawanie",
            wraplength=300,
            font=("Segoe UI", 11)
        )
        self._probe_result_label.pack(pady=10)

        btns = ttk.Frame(right)
        btns.pack(pady=10)

        ttk.Button(
            btns,
            text="Wczytaj twarz",
            command=lambda: self._load_probe_image("face", win)
        ).grid(row=0, column=0, padx=5)

        ttk.Button(
            btns,
            text="Wczytaj odcisk",
            command=lambda: self._load_probe_image("fp", win)
        ).grid(row=0, column=1, padx=5)

        ttk.Button(
            btns,
            text="Rozpoznaj",
            style="Accent.TButton",
            command=self._run_probe_identification
        ).grid(row=1, column=0, columnspan=2, pady=10)

        # === stan próbki ===
        self.probe_face_orig = None
        self.probe_fp_orig = None
        self.probe_face_feat = None
        self.probe_fp_feat = None

    # ================= LOGIKA =================

    def load_db(self):
        try:
            self.db = load_database(
                "./ds/SOCOFing/Real", "./ds/faces", limit=1000)

            self.user_list.delete(0, tk.END)
            for u in self.db:
                self.user_list.insert(tk.END, u)

            self.user_label.config(text=f"Użytkownicy (c: {len(self.db)})")

        except Exception as e:
            messagebox.showerror("Błąd", str(e))

    def on_user_select(self, event):
        if not self.db:
            return

        sel = self.user_list.curselection()
        if not sel:
            return

        self.current_user = self.user_list.get(sel[0])
        self.face_index = 0
        self.fp_index = 0

        # wczytujemy aktualne próbki jako oryginały
        self.current_face_orig = cv2.imread(
            self.db[self.current_user]["faces"][self.face_index]["path"],
            cv2.IMREAD_GRAYSCALE
        )
        self.current_fp_orig = cv2.imread(
            self.db[self.current_user]["fingerprints"][self.fp_index]["path"],
            cv2.IMREAD_GRAYSCALE
        )

        self.show_face()
        self.show_fingerprint()

# ================= OBRAZKI =================

    def _display_image(self, orig_img, max_w, max_h):
        h, w = orig_img.shape[:2]

        if max_w <= 1 or max_h <= 1:
            return None

        scale = min(max_w / w, max_h / h)

        scale = max(0.3, min(scale, 4.0))

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(orig_img, (new_w, new_h),
                             interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(resized)

        return ImageTk.PhotoImage(pil)

    def show_face(self):
        if self.current_face_orig is None:
            return

        self.update_idletasks()

        max_w = self.face_image.winfo_width()
        max_h = self.face_image.winfo_height()

        print(max_w, max_h)

        photo = self._display_image(self.current_face_orig,
                                    max_w,
                                    max_h)

        self.face_photo = photo
        self.face_image.configure(image=self.face_photo)

        face_list = self.db[self.current_user]["faces"]
        self.face_text.config(
            text=f"Próbka: {self.face_index + 1} / {len(face_list)}"
        )

    def show_fingerprint(self):
        if self.current_fp_orig is None:
            return

        self.update_idletasks()

        max_w = self.fp_image.winfo_width()
        max_h = self.fp_image.winfo_height()

        print(max_w, max_h)

        photo = self._display_image(self.current_fp_orig,
                                    max_w,
                                    max_h)

        self.fp_photo = photo
        self.fp_image.configure(image=self.fp_photo)

        fp_list = self.db[self.current_user]["fingerprints"]
        self.fp_text.config(
            text=f"Próbka: {self.fp_index + 1} / {len(fp_list)}"
        )

# ================= DYNAMICZNE SKALOWANIE =================

    def _bind_resize(self):
        self.bind("<Configure>", lambda e: (
            self.show_face(), self.show_fingerprint()))

    # ================= PRZEGLĄDANIE =================

    def next_face(self):
        self.face_index = (
            self.face_index + 1) % len(self.db[self.current_user]["faces"])
        path = self.db[self.current_user]["faces"][self.face_index]["path"]
        self.current_face_orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.show_face()

    def prev_face(self):
        self.face_index = (
            self.face_index - 1) % len(self.db[self.current_user]["faces"])
        path = self.db[self.current_user]["faces"][self.face_index]["path"]
        self.current_face_orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.show_face()

    def next_fp(self):
        self.fp_index = (
            self.fp_index + 1) % len(self.db[self.current_user]["fingerprints"])
        path = self.db[self.current_user]["fingerprints"][self.fp_index]["path"]
        self.current_fp_orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.show_fingerprint()

    def prev_fp(self):
        self.fp_index = (
            self.fp_index - 1) % len(self.db[self.current_user]["fingerprints"])
        path = self.db[self.current_user]["fingerprints"][self.fp_index]["path"]
        self.current_fp_orig = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.show_fingerprint()

    # ================= CECHY =================
    #

    def show_features(self):
        if not self.current_user:
            return

        fp_path = self.db[self.current_user]["fingerprints"][self.fp_index]["path"]
        face_path = self.db[self.current_user]["faces"][self.face_index]["path"]

        _, lbp_img = extract_fp_lbp(fp_path, return_image=True)
        _, hog_img = extract_face_lbp(face_path, return_image=True)

        win = tk.Toplevel(self)
        win.title("Wizualizacja cech biometrycznych")
        win.geometry("1920x1080")

        win.columnconfigure(0, weight=1)
        win.columnconfigure(1, weight=1)
        win.rowconfigure(0, weight=1)

        # ===== FACE / HOG =====
        face_frame = ttk.LabelFrame(win, text="Twarz – HOG", padding=10)
        face_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        face_frame.rowconfigure(0, weight=1)
        face_frame.columnconfigure(0, weight=1)

        hog_label = ttk.Label(face_frame)
        hog_label.grid(row=0, column=0, sticky="nsew")

        # ===== FINGERPRINT / LBP =====
        fp_frame = ttk.LabelFrame(win, text="Odcisk palca – LBP", padding=10)
        fp_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        fp_frame.rowconfigure(0, weight=1)
        fp_frame.columnconfigure(0, weight=1)

        lbp_label = ttk.Label(fp_frame)
        lbp_label.grid(row=0, column=0, sticky="nsew")

        # === KLUCZOWE: poczekaj aż Tk policzy rozmiary ===
        win.update_idletasks()

        # === użycie _display_image ===
        hog_photo = self._display_image(
            hog_img,
            hog_label.winfo_width(),
            hog_label.winfo_height()
        )

        lbp_photo = self._display_image(
            lbp_img,
            lbp_label.winfo_width(),
            lbp_label.winfo_height()
        )

        hog_label.configure(image=hog_photo)
        hog_label.image = hog_photo

        lbp_label.configure(image=lbp_photo)
        lbp_label.image = lbp_photo

    # ================= TEST IDENTYFIKACJI =================

    def load_probe(self):
        if not self.db:
            messagebox.showwarning("Uwaga", "Najpierw załaduj bazę danych")
            return

        face_path = filedialog.askopenfilename(
            title="Wybierz obraz twarzy",
            filetypes=[("Images", "*.jpg *.png *.bmp")]
        )
        if not face_path:
            return

        fp_path = filedialog.askopenfilename(
            title="Wybierz obraz odcisku palca",
            filetypes=[("Images", "*.BMP *.bmp *.png *.jpg")]
        )
        print(fp_path)
        if not fp_path:
            return

        try:
            # === wczytaj ORYGINAŁY do podglądu ===
            self.probe_face_orig = cv2.imread(face_path, cv2.IMREAD_GRAYSCALE)
            self.probe_fp_orig = cv2.imread(fp_path, cv2.IMREAD_GRAYSCALE)

            # === ekstrakcja cech ===
            self.probe_face_feat = extract_face_lbp(face_path)
            self.probe_fp_feat = extract_fp_lbp(fp_path)

            # === pokaż w GUI (nadpisujemy aktualne obrazy) ===
            self.current_face_orig = self.probe_face_orig
            self.current_fp_orig = self.probe_fp_orig

            self.show_face()
            self.show_fingerprint()

            # === identyfikacja ===
            predicted, scores = identify(
                self.probe_fp_feat,
                self.probe_face_feat,
                self.db
            )

            messagebox.showinfo(
                "Wynik rozpoznawania (próbka spoza bazy)",
                f"Rozpoznany użytkownik: {predicted}\n"
                f"Score fusion: {scores[predicted]['fused']:.4f}"
            )

        except Exception as e:
            messagebox.showerror("Błąd", str(e))

    def _load_probe_image(self, modality, win):
        path = filedialog.askopenfilename(
            title=f"Wybierz obraz ({modality})",
            filetypes=[("Images", "*.jpg *.png *.bmp *.BMP")]
        )
        if not path:
            return

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Błąd", "Nie można wczytać obrazu")
            return

        if modality == "face":
            self._probe_face_id_label.config(text=f"ID (twarz): {path.split("_")[1].split(".")[0]}")
            self.probe_face_orig = img
            self.probe_face_feat = extract_face_lbp(path)
            label = self._probe_face_label
        else:
            self._probe_fp_id_label.config(text=f"ID (odcisk): {path.split("__")[0].split("/")[-1]}")
            self.probe_fp_orig = img
            self.probe_fp_feat = extract_fp_lbp(path)
            label = self._probe_fp_label

        win.update_idletasks()

        photo = self._display_image(
            img,
            label.winfo_width(),
            label.winfo_height()
        )
        label.configure(image=photo)
        label.image = photo

    def _format_top5(self, scores: dict, indent="  ") -> str:
        top5 = sorted(scores.items(), key=lambda x: x[1])[:5]
        lines = []
        for i, (uid, score) in enumerate(top5, 1):
            lines.append(f"{indent}{i}. {uid} | {score:.4f}")
        return "\n".join(lines)


    def _run_probe_identification(self):
        if self.probe_face_feat is None or self.probe_fp_feat is None:
            messagebox.showwarning("Uwaga", "Najpierw załaduj obie próbki")
            return
        
        # pojedyncze modalności
        face_user, face_scores = identify_single(
            self.probe_face_feat, self.db, modality="face"
        )
        
        fp_user, fp_scores = identify_single(
            self.probe_fp_feat, self.db, modality="fp"
        )
        
        # fuzja
        fused_user, fused_scores = debug_identify(
            self.probe_fp_feat,
            self.probe_face_feat,
            self.db
        )
        
        self._probe_result_label.config(
            text=(
                f"Twarz (LBP):\n"
                f"{self._format_top5(face_scores)}\n\n"
                f"Odcisk palca (LBP):\n"
                f"{self._format_top5(fp_scores)}\n\n"
                f"Fuzja score:\n"
                f"  {fused_user} | score: {fused_scores[fused_user]['fused']:.4f}"
            )
        )

    def test_identification(self):
        if not self.db or not self.current_user:
            messagebox.showwarning("Uwaga", "Najpierw wybierz użytkownika")
            return
        fp_feat = self.db[self.current_user]["fingerprints"][self.fp_index]["features"]
        face_feat = self.db[self.current_user]["faces"][self.face_index]["features"]
        predicted, scores = identify(fp_feat, face_feat, self.db)
        messagebox.showinfo(
            "Wynik",
            f"Prawdziwy użytkownik: {self.current_user}\n"
            f"Rozpoznany użytkownik: {predicted}\n\n"
            f"Score fusion: {scores[predicted]['fused']:.4f}"
        )


if __name__ == "__main__":
    BiometricGUI().mainloop()
