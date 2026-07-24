"""Arrington Annotation Tool (AAT) Viewer — modular annotation GUI with AI assist.

This is the primary desktop tool. It reuses proven editing logic while integrating
the new modular aat.inference stack for "engine → suggestions".
"""

from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any

from PIL import Image, ImageTk
import yaml

from aat.config import get_config
from aat.dataset import (
    annotation_root_for_image_root,
    ensure_annotation_folders,
    guess_label_for_image,
    guess_label_root,
    prepare_dataset_for_annotation,
    resolve_label_path,
    scan_dataset,
    scan_viewer_images,
)
from aat.inference import get_engine
from aat.inference.protocol import DetectionEngine
from aat.io.labels import DetectionBox
from aat.io.shapes import (
    AnnotationShape,
    IMAGE_EXTENSIONS,
    parse_annotation_row,
    read_annotation_shapes,
    write_annotation_shapes,
)

# Bridge to mature editing primitives (will be further extracted over time)
from aat.annotation import (
    auto_trace_segment_points,
    canvas_rect_to_image_rect,
    remove_shapes_intersecting_rect,
)
from yolo_annotator.classes import load_class_metadata  # type: ignore


PALETTE = ("#00d084", "#ff4d4f", "#4096ff", "#faad14", "#9254de", "#13c2c2")
MAX_LISTBOX_IMAGES = 5000


class AATViewerApp:
    """Main Arrington Annotation Tool viewer with engine integration."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Arrington Annotation Tool (AAT)")

        self.single_image_var = tk.StringVar()
        self.single_label_var = tk.StringVar()
        self.dataset_root_var = tk.StringVar()
        self.image_root_var = tk.StringVar()
        self.label_root_var = tk.StringVar()
        self.data_yaml_var = tk.StringVar()
        self.folder_status_var = tk.StringVar(value="No added folders")

        # AI Assist
        self.engine_path_var = tk.StringVar()
        self.engine_status_var = tk.StringVar(value="No engine loaded")
        self.current_engine: DetectionEngine | None = None

        self.editor_mode_var = tk.StringVar(value="add")
        self.edit_class_var = tk.StringVar(value="0")
        self.trace_threshold_var = tk.StringVar(value="18")
        self.status_var = tk.StringVar(value="Choose images or load a model for AI suggestions.")
        self.position_var = tk.StringVar(value="0 / 0")

        self.images: list = []
        self.image_folder_roots: list[Path] = []
        self.annotation_folder_roots: list[Path] = []
        self.displayed_image_count = 0
        self.loading_images = False
        self.batch_annotation_running = False
        self.busy_dialog = None
        self.busy_label = None
        self.busy_progress = None
        self.index = -1
        self.class_names: list[str] = []
        self.annotation_task: str | None = None
        self.single_image_mode = False
        self.current_photo = None
        self.current_transform = None
        self.current_shapes: list[AnnotationShape] = []
        self.current_image_path = None
        self.current_label_path = None
        self.current_image_size = None
        self.dirty = False
        self.selection_start = None
        self.selection_rect_id = None

        self._build_layout()
        self.root.bind("<Left>", lambda _e: self.previous_image())
        self.root.bind("<Right>", lambda _e: self.next_image())

    def _build_layout(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(3, weight=1)

        paths = ttk.LabelFrame(self.root, text="Image and Labels")
        paths.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        paths.columnconfigure(1, weight=1)
        self._path_row(paths, 0, "Dataset Root", self.dataset_root_var, self.choose_dataset_root)
        self._path_row(paths, 1, "Image File", self.single_image_var, self.choose_single_image)
        self._path_row(paths, 2, "Label File", self.single_label_var, self.choose_single_label)
        self._folder_row(paths, 3, "Images Folder", self.image_root_var, self.choose_images, self.add_image_folder)
        self._folder_row(paths, 4, "Annotations Folder", self.label_root_var, self.choose_labels, self.add_annotation_folder)
        self._path_row(paths, 5, "data.yaml", self.data_yaml_var, self.choose_data_yaml)
        ttk.Label(paths, textvariable=self.folder_status_var).grid(row=6, column=1, sticky="w", padx=8, pady=(0, 4))
        ttk.Button(paths, text="Clear Added", command=self.clear_added_folders).grid(row=6, column=2, sticky="ew", padx=8, pady=(0, 4))
        ttk.Button(paths, text="Auto Setup", command=self.auto_setup_annotations).grid(row=6, column=3, sticky="ew", padx=8, pady=(0, 4))

        editor = ttk.LabelFrame(self.root, text="Segment Editor")
        editor.grid(row=1, column=0, sticky="ew", padx=10, pady=4)
        for c in range(8):
            editor.columnconfigure(c, weight=1)
        ttk.Label(editor, text="Mode").grid(row=0, column=0, sticky="w", padx=8)
        ttk.Combobox(editor, textvariable=self.editor_mode_var, values=("add", "remove"), state="readonly", width=10).grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Label(editor, text="Class ID").grid(row=0, column=2, sticky="w", padx=8)
        ttk.Entry(editor, textvariable=self.edit_class_var, width=8).grid(row=0, column=3, sticky="ew", padx=8)
        ttk.Label(editor, text="Trace Threshold").grid(row=0, column=4, sticky="w", padx=8)
        ttk.Entry(editor, textvariable=self.trace_threshold_var, width=8).grid(row=0, column=5, sticky="ew", padx=8)
        ttk.Button(editor, text="Save", command=self.save_current).grid(row=0, column=6, sticky="ew", padx=8)

        # Engine annotation panel
        ai = ttk.LabelFrame(self.root, text="Engine Annotation")
        ai.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 6))
        ai.columnconfigure(1, weight=1)
        ttk.Label(ai, text="Model / Engine").grid(row=0, column=0, sticky="w", padx=8)
        ttk.Entry(ai, textvariable=self.engine_path_var).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(ai, text="Browse", command=self.choose_engine).grid(row=0, column=2, padx=4)
        ttk.Button(ai, text="Load Engine", command=self.load_engine).grid(row=0, column=3, padx=4)
        ttk.Button(ai, text="Auto Setup", command=self.auto_setup_annotations).grid(row=1, column=0, sticky="ew", padx=4, pady=(4, 2))
        ttk.Button(ai, text="Annotate Current Image", command=self.suggest_current).grid(row=1, column=1, sticky="ew", padx=4, pady=(4, 2))
        ttk.Button(ai, text="Annotate All Loaded Images", command=self.suggest_all_loaded).grid(row=1, column=2, columnspan=2, sticky="ew", padx=4, pady=(4, 2))
        ttk.Button(ai, text="Auto Setup + Annotate All", command=self.auto_setup_and_annotate_all).grid(row=2, column=1, columnspan=3, sticky="ew", padx=4, pady=(2, 4))
        ttk.Label(ai, textvariable=self.engine_status_var, foreground="#0066cc").grid(row=3, column=0, columnspan=4, sticky="w", padx=8)

        viewer = ttk.Frame(self.root)
        viewer.grid(row=3, column=0, sticky="nsew", padx=10, pady=4)
        viewer.columnconfigure(1, weight=1)
        viewer.rowconfigure(0, weight=1)

        self.image_list = tk.Listbox(viewer, width=34)
        self.image_list.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        self.image_list.bind("<<ListboxSelect>>", self._select_from_list)

        self.canvas = tk.Canvas(viewer, width=960, height=640, bg="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=1, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self.render_current())
        self.canvas.bind("<ButtonPress-1>", self._selection_press)
        self.canvas.bind("<B1-Motion>", self._selection_motion)
        self.canvas.bind("<ButtonRelease-1>", self._selection_release)

        actions = ttk.Frame(self.root)
        actions.grid(row=4, column=0, sticky="ew", padx=10, pady=(4, 10))
        actions.columnconfigure(0, weight=1)
        ttk.Label(actions, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        ttk.Button(actions, text="Load Image", command=self.load_single_image).grid(row=0, column=1, padx=4)
        ttk.Button(actions, text="Load Folder", command=self.load_images).grid(row=0, column=2, padx=4)
        ttk.Button(actions, text="Previous", command=self.previous_image).grid(row=0, column=3, padx=4)
        ttk.Label(actions, textvariable=self.position_var).grid(row=0, column=4, padx=8)
        ttk.Button(actions, text="Next", command=self.next_image).grid(row=0, column=5, padx=4)

    def _path_row(self, parent, row, label, variable, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8)
        ttk.Button(parent, text="Browse", command=command).grid(row=row, column=2, sticky="ew", padx=8)

    def _folder_row(self, parent, row, label, variable, browse_command, add_command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8)
        ttk.Button(parent, text="Browse", command=browse_command).grid(row=row, column=2, sticky="ew", padx=8)
        ttk.Button(parent, text="Add", command=add_command).grid(row=row, column=3, sticky="ew", padx=8)

    # === AI Engine Integration (the modular AAT superpower) ===
    def choose_engine(self):
        selected = filedialog.askopenfilename(title="Select model", filetypes=[("Models", "*.pt *.engine *.onnx"), ("All", "*.*")])
        if selected:
            self.engine_path_var.set(selected)

    def load_engine(self):
        path = self.engine_path_var.get().strip()
        if not path:
            messagebox.showwarning("AAT Viewer", "Choose a model file first.")
            return
        try:
            engine_kwargs: dict[str, Any] = {}
            if Path(path).suffix.lower() == ".engine":
                if self.data_yaml_var.get().strip():
                    self._load_data_yaml_metadata()
                if self.class_names:
                    engine_kwargs["names"] = self.class_names
            self.current_engine = get_engine(path, **engine_kwargs)
            names = getattr(self.current_engine, "names", []) or []
            self.engine_status_var.set(f"Loaded: {Path(path).name} ({len(names)} classes)")
        except Exception as exc:
            self.current_engine = None
            self.engine_status_var.set("Failed to load engine")
            messagebox.showerror("AAT Viewer — Engine Load Failed", str(exc))

    def suggest_current(self):
        if self.index < 0 or self.index >= len(self.images):
            messagebox.showinfo("AAT Viewer", "Load an image first.")
            return
        if self.current_engine is None:
            if not self.engine_path_var.get():
                self.choose_engine()
            if self.engine_path_var.get():
                self.load_engine()
            if self.current_engine is None:
                return

        image_path = self.images[self.index]
        try:
            preds = self.current_engine.predict([image_path])
            pred = preds[0] if preds else None
            if not pred or not pred.boxes:
                messagebox.showinfo("AAT Viewer", "Engine returned no detections.")
                return

            added = 0
            for shape in self._shapes_from_boxes(pred.boxes):
                self.current_shapes.append(shape)
                added += 1
            self.dirty = True
            self.render_current()
            self.status_var.set(f"Added {added} engine annotation(s). Save when ready.")
        except Exception as exc:
            messagebox.showerror("AAT Viewer - Annotation Failed", str(exc))

    def suggest_all_loaded(self):
        if self.loading_images:
            messagebox.showinfo("AAT Viewer", "Images are still loading. Annotation will be available when loading finishes.")
            return
        if self.batch_annotation_running:
            messagebox.showinfo("AAT Viewer", "Batch annotation is already running.")
            return
        if not self.images:
            messagebox.showinfo("AAT Viewer", "Load a dataset or folder first.")
            return
        if self.current_engine is None:
            if not self.engine_path_var.get():
                self.choose_engine()
            if self.engine_path_var.get():
                self.load_engine()
            if self.current_engine is None:
                return
        total = len(self.images)
        if not messagebox.askyesno(
            "AAT Viewer",
            f"Write AI annotations for {total} image(s)? Existing label files will be replaced.",
        ):
            return

        images = [Path(image) for image in self.images]
        engine = self.current_engine
        label_context = self._label_context()
        annotation_task = self.annotation_task
        batch_size = 8

        self.batch_annotation_running = True
        self._show_busy_dialog("Annotating Images", f"Starting annotation for {total} image(s)...")
        self.status_var.set(f"Starting annotation for {total} image(s)...")

        def worker():
            written = 0
            failed = 0
            detections = 0
            try:
                for start in range(0, total, batch_size):
                    batch = images[start : start + batch_size]
                    end = min(start + len(batch), total)
                    self.root.after(0, lambda s=start + 1, e=end: self._update_busy_dialog(f"Annotating {s}-{e} / {total}..."))
                    preds = engine.predict(batch)
                    by_path = {Path(pred.image_path).resolve(): pred for pred in preds}
                    for image_path in batch:
                        pred = by_path.get(Path(image_path).resolve())
                        if pred is None or pred.error:
                            failed += 1
                            continue
                        label_path = self._label_path_from_context(image_path, label_context)
                        with Image.open(image_path) as image:
                            width, height = image.size
                        shapes = self._shapes_from_boxes(pred.boxes)
                        write_annotation_shapes(label_path, shapes, image_width=width, image_height=height, task=annotation_task)
                        detections += len(shapes)
                        written += 1
            except Exception as exc:
                self.root.after(0, lambda exc=exc: self._finish_batch_annotation_error(exc))
                return
            self.root.after(0, lambda: self._finish_batch_annotation(total, written, detections, failed))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_batch_annotation_error(self, error: Exception):
        self.batch_annotation_running = False
        self._close_busy_dialog()
        self.status_var.set("Batch annotation failed.")
        messagebox.showerror("AAT Viewer - Batch Annotation Failed", str(error))

    def _finish_batch_annotation(self, total: int, written: int, detections: int, failed: int):
        self.batch_annotation_running = False
        self._close_busy_dialog()
        if 0 <= self.index < len(self.images):
            self.render_current(force_reload=True)
        self.status_var.set(f"Saved annotations for {written}/{total} image(s), {detections} detection(s), {failed} failed.")
        messagebox.showinfo(
            "AAT Viewer",
            f"Annotation complete.\n\n"
            f"Images written: {written}/{total}\n"
            f"Detections: {detections}\n"
            f"Failed: {failed}",
        )

    # === Rest of viewer (adapted) ===
    def choose_dataset_root(self):
        sel = filedialog.askdirectory(title="Select dataset root")
        if sel:
            self._set_dataset_root(Path(sel))

    def choose_single_image(self):
        selected = filedialog.askopenfilename(title="Select image", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")])
        if selected:
            p = selected
            self.single_image_var.set(p)
            if not self.single_label_var.get():
                guess = guess_label_for_image(Path(p))
                if guess:
                    self.single_label_var.set(str(guess))
            if not self.image_root_var.get():
                self.image_root_var.set(str(Path(p).parent))

    def choose_single_label(self):
        sel = filedialog.askopenfilename(title="Select label", filetypes=[("YOLO labels", "*.txt"), ("All", "*.*")])
        if sel:
            self.single_label_var.set(sel)

    def choose_images(self):
        sel = filedialog.askdirectory(title="Select image folder")
        if sel:
            self.image_root_var.set(sel)
            label_root = guess_label_root(Path(sel)) or annotation_root_for_image_root(Path(sel))
            if not self.label_root_var.get():
                self.label_root_var.set(str(label_root))

    def choose_labels(self):
        sel = filedialog.askdirectory(title="Select labels folder")
        if sel:
            self.label_root_var.set(sel)

    def choose_data_yaml(self):
        sel = filedialog.askopenfilename(title="Select data.yaml", filetypes=[("YAML", "*.yaml *.yml"), ("All", "*.*")])
        if sel:
            self.data_yaml_var.set(sel)
            if not self.dataset_root_var.get():
                self.dataset_root_var.set(str(Path(sel).parent))
            self._load_data_yaml_metadata()

    def add_image_folder(self):
        raw = self.image_root_var.get().strip()
        if not raw:
            self.choose_images()
            raw = self.image_root_var.get().strip()
        if not raw:
            return
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            messagebox.showerror("AAT Viewer", f"Image folder not found:\n{root}")
            return
        if root not in self.image_folder_roots:
            self.image_folder_roots.append(root)
        if not self.label_root_var.get():
            self.label_root_var.set(str(annotation_root_for_image_root(root)))
        self._refresh_folder_status()

    def add_annotation_folder(self):
        raw = self.label_root_var.get().strip()
        if not raw:
            self.choose_labels()
            raw = self.label_root_var.get().strip()
        if not raw:
            return
        root = Path(raw).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if root not in self.annotation_folder_roots:
            self.annotation_folder_roots.append(root)
        self._refresh_folder_status()

    def clear_added_folders(self):
        self.image_folder_roots.clear()
        self.annotation_folder_roots.clear()
        self._refresh_folder_status()

    def auto_setup_annotations(self):
        self._auto_setup_annotations(run_annotation=False)

    def auto_setup_and_annotate_all(self):
        self._auto_setup_annotations(run_annotation=True)

    def _auto_setup_annotations(self, *, run_annotation: bool):
        root_text = self.dataset_root_var.get().strip()
        if not root_text:
            selected = filedialog.askdirectory(title="Select dataset root")
            if not selected:
                return
            root_text = selected
            self.dataset_root_var.set(root_text)

        root = Path(root_text).expanduser().resolve()
        if not root.is_dir():
            messagebox.showerror("AAT Viewer", f"Dataset folder not found:\n{root}")
            return

        if self.current_engine is None or run_annotation:
            if not self.engine_path_var.get().strip():
                self.choose_engine()
            if self.engine_path_var.get().strip():
                self.load_engine()
            if self.current_engine is None:
                messagebox.showinfo("AAT Viewer", "Load a model or engine before auto setup.")
                return

        names = self._class_names_for_setup()
        if not names:
            return

        try:
            result = prepare_dataset_for_annotation(root, names=names)
        except Exception as exc:
            messagebox.showerror("AAT Viewer", f"Auto setup failed:\n{exc}")
            return

        self.data_yaml_var.set(str(result.data_yaml))
        self.annotation_folder_roots = result.label_roots
        self._refresh_folder_status()
        self._load_data_yaml_metadata()

        # Reload engine metadata after writing data.yaml so TensorRT gets the class count.
        if self.engine_path_var.get().strip():
            self.current_engine = None
            self.load_engine()
            if self.current_engine is None:
                return

        self.status_var.set(
            f"Setup complete: {len(result.image_roots)} image root(s), {len(result.label_roots)} annotation folder(s)."
        )
        def after_loaded():
            if run_annotation:
                self.suggest_all_loaded()
                return
            if messagebox.askyesno(
                "AAT Viewer",
                f"Annotation setup complete.\n\n"
                f"data.yaml: {result.data_yaml}\n"
                f"Annotation folders: {len(result.label_roots)}\n\n"
                "Run engine annotation for all loaded images now?",
            ):
                self.suggest_all_loaded()

        self._start_load_images(after_load=after_loaded)

    def load_single_image(self):
        if not self._confirm_discard():
            return
        try:
            p = Path(self.single_image_var.get()).expanduser().resolve()
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                raise FileNotFoundError(str(p))
            if self.data_yaml_var.get():
                self._load_data_yaml_metadata()
        except Exception as e:
            messagebox.showerror("AAT Viewer", str(e))
            return
        self.single_image_mode = True
        self.images = [p]
        self.index = 0
        self.image_list.delete(0, "end")
        self.image_list.insert("end", p.name)
        self.image_list.selection_set(0)
        self.render_current(force_reload=True)

    def load_images(self):
        if not self._confirm_discard():
            return
        self._start_load_images()

    def _start_load_images(self, after_load=None):
        if self.loading_images:
            self.status_var.set("Still loading images...")
            return
        self.loading_images = True
        self._show_busy_dialog("Loading Images", "Scanning image folders...")
        self.status_var.set("Scanning image folders...")
        self.image_list.delete(0, "end")
        self.image_list.insert("end", "Scanning image folders...")

        context = {
            "dataset_root": self.dataset_root_var.get().strip(),
            "image_folder_roots": list(self.image_folder_roots),
            "annotation_folder_roots": list(self.annotation_folder_roots),
            "image_root": self.image_root_var.get().strip(),
            "data_yaml": self.data_yaml_var.get().strip(),
        }

        def worker():
            try:
                result = self._collect_images_for_load(context)
            except Exception as exc:
                self.root.after(0, lambda exc=exc: self._finish_load_images_error(exc))
                return
            self.root.after(0, lambda: self._finish_load_images(result, after_load))

        threading.Thread(target=worker, daemon=True).start()

    def _collect_images_for_load(self, context: dict[str, Any]) -> dict[str, Any]:
        dataset_root = context["dataset_root"]
        if dataset_root:
            root = Path(dataset_root).expanduser().resolve()
            annotation_roots = ensure_annotation_folders(root)
            scanned = scan_dataset(root)
            return {
                "images": [item.path for item in scanned.images],
                "annotation_roots": annotation_roots,
                "data_yaml": str(scanned.data_yaml) if scanned.data_yaml else "",
            }

        roots = context["image_folder_roots"] or (
            [Path(context["image_root"]).expanduser().resolve()] if context["image_root"] else []
        )
        if not roots:
            raise ValueError("Choose a dataset root or add at least one image folder.")
        images = [image for root in roots for image in scan_viewer_images(root)]
        annotation_roots = context["annotation_folder_roots"]
        if not annotation_roots:
            annotation_roots = [annotation_root_for_image_root(root) for root in roots]
            for label_root in annotation_roots:
                label_root.mkdir(parents=True, exist_ok=True)
        return {"images": images, "annotation_roots": annotation_roots, "data_yaml": context["data_yaml"]}

    def _finish_load_images_error(self, error: Exception):
        self.loading_images = False
        self._close_busy_dialog()
        self.image_list.delete(0, "end")
        self.status_var.set("Image loading failed.")
        messagebox.showerror("AAT Viewer", str(error))

    def _finish_load_images(self, result: dict[str, Any], after_load=None):
        self.loading_images = False
        self.single_image_mode = False
        self.images = result["images"]
        self.annotation_folder_roots = list(result["annotation_roots"])
        if result.get("data_yaml") and not self.data_yaml_var.get():
            self.data_yaml_var.set(result["data_yaml"])
        self._refresh_folder_status()
        if self.data_yaml_var.get():
            self._load_data_yaml_metadata()
        self.index = 0 if self.images else -1
        self._populate_image_list()
        self.render_current(force_reload=True)
        self._close_busy_dialog()
        if after_load is not None:
            after_load()

    def _populate_image_list(self):
        self.image_list.delete(0, "end")
        self.displayed_image_count = min(len(self.images), MAX_LISTBOX_IMAGES)
        for img in self.images[: self.displayed_image_count]:
            self.image_list.insert("end", self._display_name_for_image(Path(img)))
        if len(self.images) > self.displayed_image_count:
            remaining = len(self.images) - self.displayed_image_count
            self.image_list.insert("end", f"... {remaining} more images loaded for annotation")
        if self.index >= 0 and self.index < self.displayed_image_count:
            self.image_list.selection_set(self.index)

    def previous_image(self):
        if not self.images or not self._confirm_discard():
            return
        self.index = max(0, self.index - 1)
        self._sync_list()
        self.render_current(force_reload=True)

    def next_image(self):
        if not self.images or not self._confirm_discard():
            return
        self.index = min(len(self.images) - 1, self.index + 1)
        self._sync_list()
        self.render_current(force_reload=True)

    def render_current(self, *, force_reload=False):
        self.canvas.delete("all")
        if self.index < 0 or self.index >= len(self.images):
            self.position_var.set("0 / 0")
            self.canvas.create_text(20, 24, anchor="nw", fill="#dddddd", text="Load a dataset or folder, then load an engine to annotate images.")
            return

        image_path = self.images[self.index]
        with Image.open(image_path) as src:
            img = src.convert("RGB")
            w, h = img.size
            tf = self._fit_transform(w, h, self.canvas.winfo_width(), self.canvas.winfo_height())
            resized = img.resize((int(tf["width"]), int(tf["height"])))

        self.current_photo = ImageTk.PhotoImage(resized)
        self.current_transform = tf
        self.canvas.create_image(tf["x"], tf["y"], anchor="nw", image=self.current_photo)

        warnings = []
        label_path = self._label_path_for_current(image_path)
        if force_reload or self.current_image_path != image_path or self.current_label_path != label_path:
            self.current_shapes = read_annotation_shapes(label_path, image_width=w, image_height=h, task=self.annotation_task, warnings=warnings)
            self.dirty = False

        self.current_image_path = image_path
        self.current_label_path = label_path
        self.current_image_size = (w, h)
        for shape in self.current_shapes:
            self._draw_shape(shape, tf)

        self.position_var.set(f"{self.index + 1} / {len(self.images)}")
        rel = image_path.name
        dirty = " | unsaved" if self.dirty else ""
        self.status_var.set(f"{rel} | labels: {len(self.current_shapes)}{dirty} | {label_path}")
        if warnings:
            self.canvas.create_text(12, 12, anchor="nw", fill="#ffcc00", text=f"Warnings: {len(warnings)}")

    def _draw_shape(self, shape, tf):
        color = PALETTE[shape.class_id % len(PALETTE)]
        flat = []
        for x, y in shape.points:
            flat.extend([tf["x"] + x * tf["scale"], tf["y"] + y * tf["scale"]])
        self.canvas.create_polygon(flat, outline=color, fill="", width=2)
        if shape.points:
            x, y = shape.points[0]
            name = self.class_names[shape.class_id] if 0 <= shape.class_id < len(self.class_names) else str(shape.class_id)
            self.canvas.create_text(tf["x"] + x * tf["scale"], tf["y"] + y * tf["scale"] - 10, anchor="sw", fill=color, text=f"{name} ({shape.kind})")

    def save_current(self):
        if self.current_label_path is None or self.current_image_size is None:
            messagebox.showwarning("AAT Viewer", "Load an image before saving.")
            return
        task = self.annotation_task or ("segment" if any(s.kind == "segment" for s in self.current_shapes) else None)
        write_annotation_shapes(self.current_label_path, self.current_shapes,
                                image_width=self.current_image_size[0], image_height=self.current_image_size[1], task=task)
        self.annotation_task = task
        self.dirty = False
        self.render_current()

    # Selection handlers
    def _selection_press(self, event):
        if self.current_transform is None or self.current_image_size is None:
            return
        self.selection_start = (float(event.x), float(event.y))
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
        self.selection_rect_id = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#ffffff", dash=(4, 3), width=2)

    def _selection_motion(self, event):
        if self.selection_start is None or self.selection_rect_id is None:
            return
        self.canvas.coords(self.selection_rect_id, self.selection_start[0], self.selection_start[1], event.x, event.y)

    def _selection_release(self, event):
        if self.selection_start is None or self.current_transform is None or self.current_image_size is None:
            return
        start = self.selection_start
        self.selection_start = None
        if self.selection_rect_id is not None:
            self.canvas.delete(self.selection_rect_id)
            self.selection_rect_id = None
        rect = canvas_rect_to_image_rect(start, (float(event.x), float(event.y)), self.current_transform,
                                         image_width=self.current_image_size[0], image_height=self.current_image_size[1])
        if rect[2] - rect[0] < 3 or rect[3] - rect[1] < 3:
            return
        if self.editor_mode_var.get() == "remove":
            self._remove_shapes_in_rect(rect)
        else:
            self._add_segment_from_rect(rect)

    def _add_segment_from_rect(self, rect):
        if self.current_image_path is None:
            return
        try:
            cid = int(self.edit_class_var.get())
            thresh = float(self.trace_threshold_var.get())
        except ValueError:
            messagebox.showerror("AAT Viewer", "Class ID and threshold must be numeric.")
            return
        with Image.open(self.current_image_path) as src:
            pts = auto_trace_segment_points(src.convert("RGB"), rect, threshold=thresh)
        if pts is None:
            messagebox.showwarning("AAT Viewer", "No traceable foreground found.")
            return
        self.annotation_task = "segment"
        self.current_shapes.append(AnnotationShape(class_id=cid, kind="segment", points=pts))
        self.dirty = True
        self.render_current()

    def _remove_shapes_in_rect(self, rect):
        kept, removed = remove_shapes_intersecting_rect(self.current_shapes, rect)
        if removed <= 0:
            self.status_var.set("No annotation center found inside the box.")
            return
        self.current_shapes = kept
        self.dirty = True
        self.render_current()

    def _confirm_discard(self):
        if not self.dirty:
            return True
        return messagebox.askyesno("AAT Viewer", "Discard unsaved changes?")

    def _sync_list(self):
        self.image_list.selection_clear(0, "end")
        if 0 <= self.index < self.displayed_image_count:
            self.image_list.selection_set(self.index)
            self.image_list.see(self.index)

    def _select_from_list(self, _event):
        sel = self.image_list.curselection()
        if not sel:
            return
        if int(sel[0]) >= self.displayed_image_count:
            self.status_var.set(f"{len(self.images)} images loaded. Use Previous/Next or Annotate All Loaded Images.")
            self._sync_list()
            return
        if not self._confirm_discard():
            self._sync_list()
            return
        self.index = int(sel[0])
        self.render_current(force_reload=True)

    def _label_path_for_current(self, image_path):
        return self._label_path_for_image(Path(image_path))

    def _label_path_for_image(self, image_path: Path):
        return self._label_path_from_context(Path(image_path), self._label_context())

    def _label_context(self) -> dict[str, Any]:
        return {
            "single_image_mode": self.single_image_mode,
            "single_label": self.single_label_var.get().strip(),
            "dataset_root": self.dataset_root_var.get().strip(),
            "image_folder_roots": list(self.image_folder_roots),
            "annotation_folder_roots": list(self.annotation_folder_roots),
            "image_root": self.image_root_var.get().strip(),
            "label_root": self.label_root_var.get().strip(),
        }

    def _label_path_from_context(self, image_path: Path, context: dict[str, Any]):
        if context["single_image_mode"] and context["single_label"]:
            return context["single_label"]
        if context["single_image_mode"]:
            g = guess_label_for_image(image_path)
            return g or image_path.with_suffix(".txt")
        dataset_root = context["dataset_root"] or None
        if dataset_root:
            return resolve_label_path(image_path, images_root=Path(dataset_root))
        folder_match = self._matching_image_folder_in_roots(image_path, context["image_folder_roots"])
        if folder_match is not None:
            index, image_root = folder_match
            annotation_roots = context["annotation_folder_roots"]
            label_root = annotation_roots[index] if index < len(annotation_roots) else annotation_root_for_image_root(image_root)
            return resolve_label_path(image_path, images_root=image_root, labels_root=label_root)
        image_root = context["image_root"] or None
        label_root = context["label_root"] or None
        return resolve_label_path(image_path, images_root=Path(image_root) if image_root else None, labels_root=Path(label_root) if label_root else None)

    def _matching_image_folder(self, image_path: Path) -> tuple[int, Path] | None:
        return self._matching_image_folder_in_roots(image_path, self.image_folder_roots)

    def _matching_image_folder_in_roots(self, image_path: Path, roots: list[Path]) -> tuple[int, Path] | None:
        resolved = Path(image_path).expanduser().resolve()
        matches: list[tuple[int, Path]] = []
        for index, root in enumerate(roots):
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            matches.append((index, root))
        if not matches:
            return None
        return max(matches, key=lambda item: len(item[1].parts))

    def _display_name_for_image(self, image_path: Path) -> str:
        dataset_root = self.dataset_root_var.get().strip()
        if dataset_root:
            try:
                return str(image_path.relative_to(Path(dataset_root).expanduser().resolve()))
            except ValueError:
                pass
        folder_match = self._matching_image_folder(image_path)
        if folder_match is not None:
            _index, root = folder_match
            try:
                return str(Path(root.name) / image_path.relative_to(root))
            except ValueError:
                pass
        image_root = self.image_root_var.get().strip()
        if image_root:
            try:
                return str(image_path.relative_to(Path(image_root).expanduser().resolve()))
            except ValueError:
                pass
        return image_path.name

    def _write_prediction_for_image(self, image_path: Path, boxes: list[DetectionBox]) -> int:
        label_path = self._label_path_for_image(image_path)
        with Image.open(image_path) as image:
            width, height = image.size
        shapes = self._shapes_from_boxes(boxes)
        write_annotation_shapes(label_path, shapes, image_width=width, image_height=height, task=self.annotation_task)
        return len(shapes)

    def _shapes_from_boxes(self, boxes: list[DetectionBox]) -> list[AnnotationShape]:
        shapes: list[AnnotationShape] = []
        for box in boxes:
            x1, y1 = box.x, box.y
            x2 = box.x + box.width
            y2 = box.y + box.height
            shapes.append(
                AnnotationShape(
                    class_id=box.class_id,
                    kind="detect",
                    points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                )
            )
        return shapes

    def _class_names_for_setup(self) -> list[str] | None:
        names = list(getattr(self.current_engine, "names", []) or self.class_names or [])
        if names and not _class_names_look_generic(names):
            return names

        initial = ", ".join(self.class_names) if self.class_names else ""
        if not initial and len(names) == 1 and not names[0].startswith("class_"):
            initial = names[0]
        text = simpledialog.askstring(
            "Class Names",
            "Enter class names for data.yaml, separated by commas or new lines.",
            initialvalue=initial,
            parent=self.root,
        )
        if text is None:
            return names or ["class_0"]
        parsed = [item.strip() for chunk in text.splitlines() for item in chunk.split(",") if item.strip()]
        if not parsed:
            messagebox.showwarning("AAT Viewer", "Class names are required to create data.yaml.")
            return None
        return parsed

    def _load_data_yaml_metadata(self):
        try:
            meta = load_class_metadata(data_yaml=self.data_yaml_var.get())
            self.class_names = meta.names
            self.annotation_task = _annotation_task_from_data_yaml(self.data_yaml_var.get())
        except Exception as e:
            messagebox.showwarning("AAT Viewer", f"Could not load classes:\n{e}")
            self.class_names = []
            self.annotation_task = None

    def _fit_transform(self, iw, ih, cw, ch):
        cw = max(int(cw), 1)
        ch = max(int(ch), 1)
        scale = min(cw / iw, ch / ih)
        dw = iw * scale
        dh = ih * scale
        return {"scale": scale, "x": (cw - dw) / 2.0, "y": (ch - dh) / 2.0, "width": dw, "height": dh}

    def _set_dataset_root(self, root: Path):
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            messagebox.showerror("AAT Viewer", f"Dataset folder not found:\n{resolved}")
            return
        self.dataset_root_var.set(str(resolved))
        data_yaml = resolved / "data.yaml"
        if data_yaml.is_file():
            self.data_yaml_var.set(str(data_yaml))
            self._load_data_yaml_metadata()
        try:
            self.annotation_folder_roots = ensure_annotation_folders(resolved)
            self._refresh_folder_status()
        except Exception as exc:
            messagebox.showwarning("AAT Viewer", f"Could not create annotation folders:\n{exc}")

    def _refresh_folder_status(self):
        parts = []
        if self.image_folder_roots:
            parts.append(f"{len(self.image_folder_roots)} image folder(s)")
        if self.annotation_folder_roots:
            parts.append(f"{len(self.annotation_folder_roots)} annotation folder(s)")
        self.folder_status_var.set(", ".join(parts) if parts else "No added folders")

    def _show_busy_dialog(self, title: str, message: str):
        if self.busy_dialog is not None and self.busy_dialog.winfo_exists():
            self._update_busy_dialog(message)
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.protocol("WM_DELETE_WINDOW", lambda: None)
        frame = ttk.Frame(dialog, padding=16)
        frame.grid(row=0, column=0, sticky="nsew")
        self.busy_label = ttk.Label(frame, text=message, width=52)
        self.busy_label.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.busy_progress = ttk.Progressbar(frame, mode="indeterminate", length=360)
        self.busy_progress.grid(row=1, column=0, sticky="ew")
        self.busy_progress.start(12)
        self.busy_dialog = dialog
        self._center_dialog(dialog)
        dialog.update_idletasks()

    def _update_busy_dialog(self, message: str):
        self.status_var.set(message)
        if self.busy_label is not None:
            self.busy_label.configure(text=message)
        if self.busy_dialog is not None and self.busy_dialog.winfo_exists():
            self.busy_dialog.update_idletasks()

    def _close_busy_dialog(self):
        if self.busy_progress is not None:
            try:
                self.busy_progress.stop()
            except tk.TclError:
                pass
        if self.busy_dialog is not None and self.busy_dialog.winfo_exists():
            self.busy_dialog.destroy()
        self.busy_dialog = None
        self.busy_label = None
        self.busy_progress = None

    def _center_dialog(self, dialog):
        self.root.update_idletasks()
        dialog.update_idletasks()
        root_x = self.root.winfo_rootx()
        root_y = self.root.winfo_rooty()
        root_w = max(self.root.winfo_width(), 1)
        root_h = max(self.root.winfo_height(), 1)
        dialog_w = dialog.winfo_width()
        dialog_h = dialog.winfo_height()
        x = root_x + max(0, (root_w - dialog_w) // 2)
        y = root_y + max(0, (root_h - dialog_h) // 2)
        dialog.geometry(f"+{x}+{y}")


def _annotation_task_from_data_yaml(path: str | Path) -> str | None:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    task = str(data.get("task", "")).strip().lower()
    if task in {"detect", "segment", "obb"}:
        return task
    return None


def _class_names_look_generic(names: list[str]) -> bool:
    if not names:
        return True
    return all(name == f"class_{index}" for index, name in enumerate(names))


def main():
    root = tk.Tk()
    root.geometry("1220x780")
    AATViewerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
