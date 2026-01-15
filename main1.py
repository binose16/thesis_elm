import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Add cores directory to path
sys.path.append(str(Path(__file__).parent / 'cores'))

from cores.standard_elm import StandardELM
from cores.enhanced_elm import EnhancedELM
from cores.metrics import calculate_all_metrics
from cores.preprocessing import load_and_preprocess_data

ASSETS_DIR = Path(__file__).parent / "assets" / "simulations"


class HeatIndexForecastingSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("Heat Index Forecasting System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1a1a2e')

        # Variables
        self.current_model_standard = None
        self.current_model_enhanced = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.scaler_X = None
        self.scaler_y = None
        
        # Standard ELM metrics
        self.standard_metrics = None
        self.standard_accuracy = None
        
        # Enhanced ELM metrics
        self.enhanced_metrics = None
        self.enhanced_accuracy = None

        self.setup_ui()
        self.auto_load_dataset()
        
    def setup_ui(self):
        """Setup modern user interface"""
        # Main container with tabs
        main = tk.Frame(self.root, bg='#1a1a2e')
        main.pack(fill='both', expand=True, padx=15, pady=15)

        # Tab style
        style = ttk.Style()
        style.theme_use('default')
        style.configure('Main.TNotebook', background='#1a1a2e', borderwidth=0)
        style.configure(
            'Main.TNotebook.Tab',
            background='#0f3460',
            foreground='#ffffff',
            padding=[20, 10],
            font=('Segoe UI', 11, 'bold')
        )
        style.map(
            'Main.TNotebook.Tab',
            background=[('selected', '#e94560')],
            foreground=[('selected', '#ffffff')]
        )

        # Main notebook for Standard and Enhanced ELM tabs
        self.main_notebook = ttk.Notebook(main, style='Main.TNotebook')
        self.main_notebook.pack(fill='both', expand=True)

        # Standard ELM Tab
        self.standard_frame = tk.Frame(self.main_notebook, bg='#1a1a2e')
        self.main_notebook.add(self.standard_frame, text='Standard ELM')
        self.setup_standard_elm_tab()

        # Enhanced ELM Tab
        self.enhanced_frame = tk.Frame(self.main_notebook, bg='#1a1a2e')
        self.main_notebook.add(self.enhanced_frame, text='Enhanced ELM')
        self.setup_enhanced_elm_tab()

        # Real-Time Prediction Tab
        self.realtime_frame = tk.Frame(self.main_notebook, bg='#1a1a2e')
        self.main_notebook.add(self.realtime_frame, text='Real-Time Prediction')
        self.setup_realtime_tab()

    def setup_standard_elm_tab(self):
        """Setup Standard ELM tab"""
        # Left panel for controls
        left = tk.Frame(self.standard_frame, bg='#16213e', relief='flat', bd=0, width=280)
        left.pack(side='left', fill='y', padx=(0, 10))
        left.pack_propagate(False)

        container = tk.Frame(left, bg='#16213e')
        container.pack(fill='both', expand=True, padx=20, pady=20)

        # Hidden Neurons Input
        neurons_card = self.create_card(container, "Hidden Neurons")
        tk.Label(
            neurons_card,
            text="Number of neurons:",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff'
        ).pack(anchor='w', pady=(0, 5))

        self.standard_neurons_entry = tk.Entry(
            neurons_card,
            font=('Segoe UI', 11),
            bg='#1a1a2e',
            fg='#ffffff',
            insertbackground='#e94560',
            relief='flat'
        )
        self.standard_neurons_entry.insert(0, "50")
        self.standard_neurons_entry.pack(fill='x', pady=5)

        # Forecast Button
        forecast_card = self.create_card(container, "Run Forecasting")
        forecast_btn = self.create_button(
            forecast_card, "🚀 Run Forecast",
            self.run_standard_forecast,
            '#00d9ff'
        )
        forecast_btn.pack(fill='x', pady=5)

        self.standard_status_label = tk.Label(
            forecast_card,
            text="Ready to forecast",
            font=('Segoe UI', 9),
            bg='#0f3460',
            fg='#a0a0a0',
            wraplength=220
        )
        self.standard_status_label.pack(pady=10)

        # Metrics Display (in side panel)
        self.create_standard_metrics_display(container)

        # Compare Models Button
        compare_card = self.create_card(container, "Model Comparison")
        compare_btn = self.create_button(
            compare_card, "📊 Compare Models",
            self.show_model_comparison,
            '#ff6b6b'
        )
        compare_btn.pack(fill='x', pady=5)

        # Right panel for results
        right = tk.Frame(self.standard_frame, bg='#16213e', relief='flat', bd=0)
        right.pack(side='right', fill='both', expand=True)

        self.setup_standard_results(right)

    def setup_enhanced_elm_tab(self):
        """Setup Enhanced ELM tab"""
        # Left panel for controls
        left = tk.Frame(self.enhanced_frame, bg='#16213e', relief='flat', bd=0, width=280)
        left.pack(side='left', fill='y', padx=(0, 10))
        left.pack_propagate(False)

        container = tk.Frame(left, bg='#16213e')
        container.pack(fill='both', expand=True, padx=20, pady=20)

        # Min/Max Hidden Neurons Input
        neurons_card = self.create_card(container, "Hidden Neurons Range")
        tk.Label(
            neurons_card,
            text="Min neurons:",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff'
        ).pack(anchor='w', pady=(0, 5))

        self.enhanced_min_entry = tk.Entry(
            neurons_card,
            font=('Segoe UI', 11),
            bg='#1a1a2e',
            fg='#ffffff',
            insertbackground='#e94560',
            relief='flat'
        )
        self.enhanced_min_entry.insert(0, "1")
        self.enhanced_min_entry.pack(fill='x', pady=5)

        tk.Label(
            neurons_card,
            text="Max neurons:",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff'
        ).pack(anchor='w', pady=(10, 5))

        self.enhanced_max_entry = tk.Entry(
            neurons_card,
            font=('Segoe UI', 11),
            bg='#1a1a2e',
            fg='#ffffff',
            insertbackground='#e94560',
            relief='flat'
        )
        self.enhanced_max_entry.insert(0, "200")
        self.enhanced_max_entry.pack(fill='x', pady=5)

        # Optimal Neurons Display
        optimal_card = self.create_card(container, "Optimal Neurons")
        self.enhanced_optimal_label = tk.Label(
            optimal_card,
            text="Not optimized yet",
            font=('Segoe UI', 11, 'bold'),
            bg='#0f3460',
            fg='#00ff88'
        )
        self.enhanced_optimal_label.pack(pady=5)

        # Forecast Button
        forecast_card = self.create_card(container, "Run Forecasting")
        forecast_btn = self.create_button(
            forecast_card, "🚀 Run Forecast",
            self.run_enhanced_forecast,
            '#00d9ff'
        )
        forecast_btn.pack(fill='x', pady=5)

        self.enhanced_status_label = tk.Label(
            forecast_card,
            text="Ready to forecast",
            font=('Segoe UI', 9),
            bg='#0f3460',
            fg='#a0a0a0',
            wraplength=220
        )
        self.enhanced_status_label.pack(pady=10)

        # Metrics Display (in side panel)
        self.create_enhanced_metrics_display(container)

        # Right panel for results
        right = tk.Frame(self.enhanced_frame, bg='#16213e', relief='flat', bd=0)
        right.pack(side='right', fill='both', expand=True)

        self.setup_enhanced_results(right)

    def setup_realtime_tab(self):
        container = tk.Frame(self.realtime_frame, bg='#16213e')
        container.pack(fill='both', expand=True, padx=30, pady=30)

        tk.Label(
            container,
            text="Real-Time Heat Index Prediction",
            font=('Segoe UI', 16, 'bold'),
            bg='#16213e',
            fg='#00ff88'
        ).pack(pady=(0, 20))

        # Temperature Input
        tk.Label(container, text="Temperature (°C):", bg='#16213e', fg='white').pack(anchor='w')
        self.temp_entry = tk.Entry(container, font=('Segoe UI', 11))
        self.temp_entry.pack(fill='x', pady=5)

        # Humidity Input
        tk.Label(container, text="Relative Humidity (%):", bg='#16213e', fg='white').pack(anchor='w')
        self.rh_entry = tk.Entry(container, font=('Segoe UI', 11))
        self.rh_entry.pack(fill='x', pady=5)

        # Predict Button
        tk.Button(
            container,
            text="🔍 Predict Heat Index",
            command=self.run_realtime_prediction,
            bg='#1a1a2e',
            fg='white',
            font=('Segoe UI', 11, 'bold'),
            height=2
        ).pack(pady=15)

        # Results
        self.realtime_result_label = tk.Label(
            container,
            text="Awaiting input...",
            font=('Segoe UI', 12),
            bg='#16213e',
            fg='#a0a0a0',
            justify='left'
        )
        self.realtime_result_label.pack(pady=10)

    def setup_standard_results(self, parent):
        """Setup Standard ELM results panel"""
        # Single scrollable container for everything
        canvas = tk.Canvas(parent, bg='#16213e', highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self.standard_scrollable_frame = tk.Frame(canvas, bg='#16213e')

        self.standard_scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.standard_scrollable_frame, anchor="nw", width=canvas.winfo_width())
        
        # Bind canvas width changes to update window width
        def on_canvas_configure(event):
            canvas.itemconfig(canvas.find_withtag("all")[0], width=event.width)
        canvas.bind("<Configure>", on_canvas_configure)

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scrollbar.pack(side="right", fill="y", padx=(0, 20), pady=20)

        # Add forecast display at the top
        self.create_standard_forecast_display(self.standard_scrollable_frame)
        
        # Add spacing
        tk.Frame(self.standard_scrollable_frame, bg='#16213e', height=30).pack()

        # Populate all SOPs below the forecast
        self.populate_standard_sop_tabs(parent=self.standard_scrollable_frame)

    def setup_enhanced_results(self, parent):
        """Setup Enhanced ELM results panel"""
        # Single scrollable container for everything
        canvas = tk.Canvas(parent, bg='#16213e', highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self.enhanced_scrollable_frame = tk.Frame(canvas, bg='#16213e')

        self.enhanced_scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.enhanced_scrollable_frame, anchor="nw", width=canvas.winfo_width())
        
        # Bind canvas width changes to update window width
        def on_canvas_configure(event):
            canvas.itemconfig(canvas.find_withtag("all")[0], width=event.width)
        canvas.bind("<Configure>", on_canvas_configure)

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scrollbar.pack(side="right", fill="y", padx=(0, 20), pady=20)

        # Add forecast display at the top
        self.create_enhanced_forecast_display(self.enhanced_scrollable_frame)
        
        # Add spacing
        tk.Frame(self.enhanced_scrollable_frame, bg='#16213e', height=30).pack()

        # Populate all SOPs below the forecast
        self.populate_enhanced_sop_tabs(parent=self.enhanced_scrollable_frame)



    def create_standard_forecast_display(self, parent):
        """Create Standard ELM forecast display"""
        title_frame = tk.Frame(parent, bg='#16213e')
        title_frame.pack(fill='x', pady=(0, 10))

        tk.Label(
            title_frame,
            text="📅 Today's Heat Index Forecast",
            font=('Segoe UI', 16, 'bold'),
            bg='#16213e',
            fg='#ffffff'
        ).pack(anchor='w')

        forecast_card = tk.Frame(parent, bg='#0f3460', height=200)
        forecast_card.pack(fill='x')
        forecast_card.pack_propagate(False)

        center = tk.Frame(forecast_card, bg='#0f3460')
        center.place(relx=0.5, rely=0.5, anchor='center')

        self.standard_forecast_value = tk.Label(
            center,
            text="--°C",
            font=('Segoe UI', 48, 'bold'),
            bg='#0f3460',
            fg='#7f8c8d'
        )
        self.standard_forecast_value.pack(pady=(0, 10))

        self.standard_forecast_category = tk.Label(
            center,
            text="Waiting for forecast...",
            font=('Segoe UI', 18, 'bold'),
            bg='#0f3460',
            fg='#7f8c8d'
        )
        self.standard_forecast_category.pack()

        self.standard_forecast_info = tk.Label(
            center,
            text="Click 'Run Forecast' to predict",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#a0a0a0'
        )
        self.standard_forecast_info.pack(pady=(10, 0))

    def create_enhanced_forecast_display(self, parent):
        """Create Enhanced ELM forecast display"""
        title_frame = tk.Frame(parent, bg='#16213e')
        title_frame.pack(fill='x', pady=(0, 10))

        tk.Label(
            title_frame,
            text="📅 Today's Heat Index Forecast",
            font=('Segoe UI', 16, 'bold'),
            bg='#16213e',
            fg='#ffffff'
        ).pack(anchor='w')

        forecast_card = tk.Frame(parent, bg='#0f3460', height=200)
        forecast_card.pack(fill='x')
        forecast_card.pack_propagate(False)

        center = tk.Frame(forecast_card, bg='#0f3460')
        center.place(relx=0.5, rely=0.5, anchor='center')

        self.enhanced_forecast_value = tk.Label(
            center,
            text="--°C",
            font=('Segoe UI', 48, 'bold'),
            bg='#0f3460',
            fg='#7f8c8d'
        )
        self.enhanced_forecast_value.pack(pady=(0, 10))

        self.enhanced_forecast_category = tk.Label(
            center,
            text="Waiting for forecast...",
            font=('Segoe UI', 18, 'bold'),
            bg='#0f3460',
            fg='#7f8c8d'
        )
        self.enhanced_forecast_category.pack()

        self.enhanced_forecast_info = tk.Label(
            center,
            text="Click 'Run Forecast' to predict",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#a0a0a0'
        )
        self.enhanced_forecast_info.pack(pady=(10, 0))

    def create_standard_metrics_display(self, parent):
        """Create Standard ELM metrics display"""
        metrics_card = self.create_card(parent, "Model Performance Metrics")

        # Metrics stacked vertically for side panel
        self.standard_accuracy_label = tk.Label(
            metrics_card,
            text="R² Score: --",
            font=('Segoe UI', 10, 'bold'),
            bg='#0f3460',
            fg='#00ff88',
            anchor='w'
        )
        self.standard_accuracy_label.pack(fill='x', pady=3)

        self.standard_rmse_label = tk.Label(
            metrics_card,
            text="RMSE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.standard_rmse_label.pack(fill='x', pady=3)

        self.standard_mse_label = tk.Label(
            metrics_card,
            text="MSE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.standard_mse_label.pack(fill='x', pady=3)

        self.standard_mae_label = tk.Label(
            metrics_card,
            text="MAE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.standard_mae_label.pack(fill='x', pady=3)

    def create_enhanced_metrics_display(self, parent):
        """Create Enhanced ELM metrics display"""
        metrics_card = self.create_card(parent, "Model Performance Metrics")

        # Metrics stacked vertically for side panel
        self.enhanced_accuracy_label = tk.Label(
            metrics_card,
            text="R² Score: --",
            font=('Segoe UI', 10, 'bold'),
            bg='#0f3460',
            fg='#00ff88',
            anchor='w'
        )
        self.enhanced_accuracy_label.pack(fill='x', pady=3)

        self.enhanced_rmse_label = tk.Label(
            metrics_card,
            text="RMSE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.enhanced_rmse_label.pack(fill='x', pady=3)

        self.enhanced_mse_label = tk.Label(
            metrics_card,
            text="MSE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.enhanced_mse_label.pack(fill='x', pady=3)

        self.enhanced_mae_label = tk.Label(
            metrics_card,
            text="MAE: --",
            font=('Segoe UI', 10),
            bg='#0f3460',
            fg='#ffffff',
            anchor='w'
        )
        self.enhanced_mae_label.pack(fill='x', pady=3)

    def create_card(self, parent, title):
        card = tk.Frame(parent, bg='#0f3460', relief='flat', bd=0)
        card.pack(fill='x', pady=(0, 15))

        tk.Label(
            card,
            text=title,
            font=('Segoe UI', 12, 'bold'),
            bg='#0f3460',
            fg='#e94560'
        ).pack(anchor='w', padx=15, pady=(15, 10))

        content = tk.Frame(card, bg='#0f3460')
        content.pack(fill='x', padx=15, pady=(0, 15))

        return content

    def create_button(self, parent, text, command, color, active=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=('Segoe UI', 10, 'bold'),
            bg=color if active else '#1a1a2e',
            fg='#ffffff',
            activebackground=color,
            activeforeground='#ffffff',
            relief='flat',
            cursor='hand2',
            height=2
        )

    def show_custom_dialog(self, title, message):
        """Show a custom dialog with larger text, similar to messagebox but bigger"""
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.configure(bg='SystemButtonFace')
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Message text with font size 12
        message_label = tk.Label(
            dialog,
            text=message,
            font=('Segoe UI', 12),
            bg='SystemButtonFace',
            fg='SystemWindowText',
            justify='left'
        )
        message_label.pack(pady=25, padx=30, anchor='w')
        
        # OK button frame
        button_frame = tk.Frame(dialog, bg='SystemButtonFace')
        button_frame.pack(side='bottom', fill='x', pady=15)
        
        ok_btn = tk.Button(
            button_frame,
            text="OK",
            command=dialog.destroy,
            font=('Segoe UI', 10),
            width=10,
            height=1
        )
        ok_btn.pack()
        
        # Update to get actual size, then resize to fit content
        dialog.update_idletasks()
        width = max(400, message_label.winfo_reqwidth() + 60)
        height = message_label.winfo_reqheight() + ok_btn.winfo_reqheight() + 80
        
        # Center the dialog on the screen
        x = (dialog.winfo_screenwidth() // 2) - (width // 2)
        y = (dialog.winfo_screenheight() // 2) - (height // 2)
        dialog.geometry(f"{width}x{height}+{x}+{y}")
        
        # Make Enter key close the dialog
        dialog.bind('<Return>', lambda e: dialog.destroy())
        dialog.bind('<Escape>', lambda e: dialog.destroy())
        ok_btn.focus_set()
        
        dialog.wait_window()

    def auto_load_dataset(self):
        """Load dataset"""
        default_path = Path(__file__).parent / 'data' / 'heat_index_with_HI.csv'
        if not default_path.exists():
            self.standard_status_label.config(text="Dataset missing: data/heat_index_with_HI.csv", fg='#e94560')
            self.enhanced_status_label.config(text="Dataset missing: data/heat_index_with_HI.csv", fg='#e94560')
            return

        try:
            result = load_and_preprocess_data(str(default_path))
            self.X_train = result['X_train']
            self.y_train = result['y_train']
            self.X_val = result.get('X_val', result['X_test'])
            self.y_val = result.get('y_val', result['y_test'])
            self.X_test = result['X_test']
            self.y_test = result['y_test']
            self.scaler_X = result['scaler_X']
            self.scaler_y = result['scaler_y']
            self.raw_feature_means = result['raw_feature_means']

            self.feature_means = np.mean(
                np.vstack([self.X_train, self.X_val, self.X_test]),
                axis=0
            )

            status_text = f"✓ Dataset loaded\n{len(self.X_train)} training samples"
            self.standard_status_label.config(text=status_text, fg='#00ff88')
            self.enhanced_status_label.config(text=status_text, fg='#00ff88')
        except Exception as e:
            error_text = f"Dataset load failed: {e}"
            self.standard_status_label.config(text=error_text, fg='#e94560')
            self.enhanced_status_label.config(text=error_text, fg='#e94560')

    def run_standard_forecast(self):
        """Run Standard ELM forecasting"""
        if self.X_train is None:
            messagebox.showwarning("Warning", "Dataset not loaded!")
            return

        try:
            self.standard_status_label.config(text="Training model...", fg='#00d9ff')
            self.root.update()

            try:
                neurons = int(self.standard_neurons_entry.get())
                if neurons < 1 or neurons > 1200:
                    raise ValueError()
            except:
                messagebox.showerror("Error", "Enter valid neurons (1-1200)")
                self.standard_status_label.config(text="Ready to forecast", fg='#a0a0a0')
                return

            model = StandardELM(hidden_neurons=neurons)
            model.fit(self.X_train, self.y_train)  # Train on training data only
            self.current_model_standard = model

            # ===== FORECAST COMPARISON HAPPENS HERE =====
            # Step 1: Make predictions on TEST data (never seen during training)
            y_pred = model.predict(self.X_test)
            
            # Step 2: Convert predictions and actual values back to original scale (°C)
            pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
            
            # Step 3: Compare predictions vs actual values to calculate metrics
            # This compares: pred_original[i] vs y_test_original[i] for each test sample
            # Then calculates: RMSE, MSE, MAE, MAPE
            self.standard_metrics = calculate_all_metrics(y_test_original, pred_original)
            
            # Calculate accuracy (R² score)
            ss_res = np.sum((y_test_original - pred_original) ** 2)
            ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
            self.standard_accuracy = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            today_prediction = float(pred_original[-1])

            self.update_standard_forecast_display(today_prediction)
            self.update_standard_metrics_display()

            self.standard_status_label.config(
                text=f"✓ Forecast complete\nR² Score: {self.standard_accuracy:.4f}",
                fg='#00ff88'
            )

            self.show_custom_dialog(
                "Success",
                f"Forecasting complete!\n\nModel: Standard ELM\nNeurons: {model.hidden_neurons}\nR² Score: {self.standard_accuracy:.4f}\nToday's Heat Index: {today_prediction:.1f}°C"
            )

        except Exception as e:
            messagebox.showerror("Error", f"Forecasting failed:\n{str(e)}")
            self.standard_status_label.config(text="Forecast failed", fg='#e94560')

    def run_enhanced_forecast(self):
        """Run Enhanced ELM forecasting"""
        if self.X_train is None:
            messagebox.showwarning("Warning", "Dataset not loaded!")
            return

        try:
            self.enhanced_status_label.config(text="Finding optimal neurons...", fg='#00d9ff')
            self.root.update()

            try:
                min_hidden = int(self.enhanced_min_entry.get())
                max_hidden = int(self.enhanced_max_entry.get())
                if min_hidden < 1 or max_hidden < min_hidden or max_hidden > 1000:
                    raise ValueError()
            except:
                messagebox.showerror("Error", "Enter valid min/max neurons (1-1000, min < max)")
                self.enhanced_status_label.config(text="Ready to forecast", fg='#a0a0a0')
                return

            # Run GA optimization
            enhanced = EnhancedELM(num_layers=2, random_state=42)
            optimal = enhanced.ga_optimize_hidden_neurons(
                self.X_train, self.y_train, self.X_val, self.y_val,
                min_hidden=min_hidden, max_hidden=max_hidden
            )
            self.enhanced_optimal_label.config(text=f"Optimal: {optimal} neurons", fg='#00ff88')

            self.enhanced_status_label.config(text="Training model...", fg='#00d9ff')
            self.root.update()

            model = EnhancedELM(hidden_neurons=optimal, num_layers=2, random_state=42)
            model.fit(self.X_train, self.y_train)  # Train on training data only
            self.current_model_enhanced = model

            # ===== FORECAST COMPARISON HAPPENS HERE =====
            # Step 1: Make predictions on TEST data (never seen during training)
            y_pred = model.predict(self.X_test)
            
            # Step 2: Convert predictions and actual values back to original scale (°C)
            pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
            
            # Step 3: Compare predictions vs actual values to calculate metrics
            # This compares: pred_original[i] vs y_test_original[i] for each test sample
            # Then calculates: RMSE, MSE, MAE, MAPE
            self.enhanced_metrics = calculate_all_metrics(y_test_original, pred_original)
            
            # Calculate accuracy (R² score)
            ss_res = np.sum((y_test_original - pred_original) ** 2)
            ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
            self.enhanced_accuracy = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            today_prediction = float(pred_original[-1])

            self.update_enhanced_forecast_display(today_prediction)
            self.update_enhanced_metrics_display()

            self.enhanced_status_label.config(
                text=f"✓ Forecast complete\nR² Score: {self.enhanced_accuracy:.4f}",
                fg='#00ff88'
            )

            self.show_custom_dialog(
                "Success",
                f"Forecasting complete!\n\nModel: Enhanced ELM\nOptimal Neurons: {optimal}\nR² Score: {self.enhanced_accuracy:.4f}\nToday's Heat Index: {today_prediction:.1f}°C"
            )

        except Exception as e:
            messagebox.showerror("Error", f"Forecasting failed:\n{str(e)}")
            self.enhanced_status_label.config(text="Forecast failed", fg='#e94560')

    def run_realtime_prediction(self):
        if self.current_model_standard is None or self.current_model_enhanced is None:
            messagebox.showwarning(
                "Models Not Ready",
                "Please run both Standard and Enhanced ELM forecasts first."
            )
            return

        try:
            temp = float(self.temp_entry.get())   # T2M
            rh = float(self.rh_entry.get())       # RH2M
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter numeric values.")
            return

        # Build RAW input vector (8 features)
        X_input_raw = self.raw_feature_means.copy()

        # Inject real-time values at correct indices
        X_input_raw[3] = temp     # T2M
        X_input_raw[4] = rh       # RH2M

        # Optional: set today's date
        today = pd.Timestamp.today()
        X_input_raw[0] = today.year
        X_input_raw[1] = today.month
        X_input_raw[2] = today.day

        # Scale using training scaler
        X_input_scaled = self.scaler_X.transform(X_input_raw.reshape(1, -1))

        # Predict
        y_std_scaled = self.current_model_standard.predict(X_input_scaled)
        y_enh_scaled = self.current_model_enhanced.predict(X_input_scaled)

        # Inverse scale
        y_std = self.scaler_y.inverse_transform(y_std_scaled.reshape(-1, 1))[0, 0]
        y_enh = self.scaler_y.inverse_transform(y_enh_scaled.reshape(-1, 1))[0, 0]

        self.realtime_result_label.config(
            text=(
                f"Standard ELM Heat Index: {y_std:.2f} °C\n"
                f"Enhanced ELM Heat Index: {y_enh:.2f} °C\n"
                f"Difference: {abs(y_std - y_enh):.2f} °C"
            ),
            fg="white"
        )

    def update_standard_forecast_display(self, heat_index):
        import datetime

        category, color = self.classify_heat_index(heat_index)
        self.standard_forecast_value.config(text=f"{heat_index:.1f}°C", fg=color)

        emoji = "✅" if heat_index < 27 else "⚠️" if heat_index < 42 else "🔥"
        self.standard_forecast_category.config(text=f"{emoji} {category.upper()}", fg=color)

        today = datetime.datetime.now().strftime("%B %d, %Y")
        self.standard_forecast_info.config(text=f"Forecasted for {today}", fg='#ffffff')

    def update_enhanced_forecast_display(self, heat_index):
        import datetime

        category, color = self.classify_heat_index(heat_index)
        self.enhanced_forecast_value.config(text=f"{heat_index:.1f}°C", fg=color)

        emoji = "✅" if heat_index < 27 else "⚠️" if heat_index < 42 else "🔥"
        self.enhanced_forecast_category.config(text=f"{emoji} {category.upper()}", fg=color)

        today = datetime.datetime.now().strftime("%B %d, %Y")
        self.enhanced_forecast_info.config(text=f"Forecasted for {today}", fg='#ffffff')

    def update_standard_metrics_display(self):
        """Update Standard ELM metrics display"""
        if self.standard_metrics and self.standard_accuracy is not None:
            self.standard_accuracy_label.config(text=f"R² Score: {self.standard_accuracy:.4f}")
            self.standard_rmse_label.config(text=f"RMSE: {self.standard_metrics['RMSE']:.4f}")
            self.standard_mse_label.config(text=f"MSE: {self.standard_metrics['MSE']:.4f}")
            self.standard_mae_label.config(text=f"MAE: {self.standard_metrics['MAE']:.4f}")

    def update_enhanced_metrics_display(self):
        """Update Enhanced ELM metrics display"""
        if self.enhanced_metrics and self.enhanced_accuracy is not None:
            self.enhanced_accuracy_label.config(text=f"R² Score: {self.enhanced_accuracy:.4f}")
            self.enhanced_rmse_label.config(text=f"RMSE: {self.enhanced_metrics['RMSE']:.4f}")
            self.enhanced_mse_label.config(text=f"MSE: {self.enhanced_metrics['MSE']:.4f}")
            self.enhanced_mae_label.config(text=f"MAE: {self.enhanced_metrics['MAE']:.4f}")

    def populate_standard_sop_tabs(self, parent):
        """Populate Standard ELM SOP sections vertically in scrollable area"""
        self.create_standard_sop1(parent)
        self.create_standard_sop2(parent)
        self.create_standard_sop3(parent)

    def populate_enhanced_sop_tabs(self, parent):
        """Populate Enhanced ELM SOP sections vertically in scrollable area"""
        self.create_enhanced_sop1(parent)
        self.create_enhanced_sop2(parent)
        self.create_enhanced_sop3(parent)

    # ---------- Image Loader (Standardized) ----------
    def _load_and_place_image(self, parent_frame: tk.Frame, filename: str, max_size=(450, 300)):
        path = ASSETS_DIR / filename
        if not path.exists():
            lbl = tk.Label(parent_frame, text=f"(Missing)\n{filename}", bg=parent_frame.cget("bg"), fg='#a0a0a0')
            lbl.place(relx=0.5, rely=0.5, anchor='center')
            return None
        
        try:
            img = Image.open(path)
            original_width, original_height = img.size
            max_width, max_height = max_size
            
            # Keep Aspect Ratio (Contain)
            ratio = min(max_width / original_width, max_height / original_height)
            new_width = int(original_width * ratio)
            new_height = int(original_height * ratio)
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            # Container for centering
            container = tk.Frame(parent_frame, bg=parent_frame.cget("bg"))
            container.place(relx=0.5, rely=0.5, anchor='center')
            
            lbl = tk.Label(container, image=photo, bg=parent_frame.cget("bg"))
            lbl.pack()
            lbl.image = photo 
            return photo
        except Exception as e:
            return None

    # ---------- SOP 1: Side-by-Side (Image Left, Table Right) ----------
    def create_standard_sop1(self, parent):
        # Title
        tk.Label(parent, text="Single Layer Algorithms for Heat Index Forecasting", 
                 font=('Segoe UI', 14, 'bold'), bg='#16213e', fg='#00ff88').pack(pady=(20, 15))

        # Container for content
        container = tk.Frame(parent, bg='#0f3460')
        container.pack(fill='x', padx=20, pady=10)

        # Content Grid (Left=Image, Right=Table)
        content_frame = tk.Frame(container, bg='#0f3460')
        content_frame.pack(pady=20)

        # --- LEFT: IMAGE (640x443 Ratio) ---
        img_frame = tk.Frame(content_frame, bg='#c8e6f5', width=450, height=310) 
        img_frame.pack(side='left', padx=(20, 15))
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop1_standard.png", max_size=(450, 310))

        # --- RIGHT: TABLE ---
        table_frame = tk.Frame(content_frame, bg='#0f3460', width=280)
        table_frame.pack(side='right', fill='y', padx=(0, 20))
        table_frame.pack_propagate(False)
        
        header = tk.Frame(table_frame, bg='#0f3460', height=35)
        header.pack(fill='x')
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, weight=0)
        tk.Label(header, text="Algorithm", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
        tk.Label(header, text="RMSE", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)

        data = [("ELM", "1.3349"), ("ANN", "0.2753"), ("MLP", "0.5239")]
        for algo, rmse in data:
            row = tk.Frame(table_frame, bg='#0f3460', height=30)
            row.pack(fill='x', pady=1)
            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=0)
            tk.Label(row, text=algo, bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(row, text=rmse, bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)

    # ---------- SOP 2: Side-by-Side (Image Left, Metrics Right) ----------
    def create_standard_sop2(self, parent):
        # Title
        tk.Label(parent, text="ELM Instability Analysis (100 Trials)", 
                 font=('Segoe UI', 14, 'bold'), bg='#16213e', fg='#00ff88').pack(pady=(20, 15))

        # Container for content
        container = tk.Frame(parent, bg='#0f3460')
        container.pack(fill='x', padx=20, pady=10)

        # Content Grid
        content_frame = tk.Frame(container, bg='#0f3460')
        content_frame.pack(pady=20)

        # --- LEFT: IMAGE (1400x600 Ratio) ---
        img_frame = tk.Frame(content_frame, bg='#c8e6f5', width=750, height=321)
        img_frame.pack(side='left', padx=(20, 15))
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop2_standard.png", max_size=(750, 321))

        # --- RIGHT: METRICS ---
        metrics_frame = tk.Frame(content_frame, bg='#0f3460', width=280)
        metrics_frame.pack(side='right', fill='y', padx=(0, 20))
        metrics_frame.pack_propagate(False)
        
        metrics_content = tk.Frame(metrics_frame, bg='#0f3460')
        metrics_content.place(relx=0.5, rely=0.5, anchor='center', width=260)

        tk.Label(metrics_content, text="Metrics:", font=('Segoe UI', 11, 'bold'), bg='#0f3460', fg='#fff').pack(anchor='w', pady=(0,5))
        
        metrics = [("MSE Range:", "0.21 to 0.29"), ("Mean MSE:", "0.25004"), ("Std. Dev:", "0.01475")]
        for lbl, val in metrics:
            row = tk.Frame(metrics_content, bg='#0f3460', height=30)
            row.pack(fill='x', pady=1)
            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=0)
            tk.Label(row, text=lbl, bg='#0f3460', fg='#fff', font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(row, text=val, bg='#0f3460', fg='#fff', font=('Segoe UI', 9)).grid(row=0, column=1, sticky='e', padx=5)

    # ---------- SOP 3: Centered Image ----------
    def create_standard_sop3(self, parent):
        # Title
        tk.Label(parent, text="Underfitting and Overfitting in ELM", 
                 font=('Segoe UI', 14, 'bold'), bg='#16213e', fg='#00ff88').pack(pady=(20, 15))

        # Container for content
        container = tk.Frame(parent, bg='#0f3460')
        container.pack(fill='x', padx=20, pady=10)

        # --- IMAGE (Centered) ---
        img_frame = tk.Frame(container, bg='#c8e6f5', width=650, height=310)
        img_frame.pack(pady=20)
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop3_standard.png", max_size=(650, 310))

    # ---------- ENHANCED SOP (Standardized Centered) ----------
    def create_enhanced_sop1(self, parent):
        self._create_enhanced_generic(parent, "sop1_enhanced.png", "Enhanced ELM - SOP 1")
    def create_enhanced_sop2(self, parent):
        self._create_enhanced_generic(parent, "sop2_enhanced.png", "Enhanced ELM - SOP 2")
    def create_enhanced_sop3(self, parent):
        self._create_enhanced_generic(parent, "sop3_enhanced.png", "Enhanced ELM - SOP 3")

    def _create_enhanced_generic(self, parent, img_name, title):
        # Title
        tk.Label(parent, text=title, font=('Segoe UI', 14, 'bold'), bg='#16213e', fg='#00ff88').pack(pady=(20, 15))

        # Container for content
        container = tk.Frame(parent, bg='#0f3460')
        container.pack(fill='x', padx=20, pady=10)

        # --- Content Row: Image | Table or Metrics --- #
        content_row = tk.Frame(container, bg='#0f3460')
        content_row.pack(pady=20)

        # --- IMAGE ---
        if "SOP 1" in title or "SOP 3" in title:
            img_holder = tk.Frame(content_row, bg='#c8e6f5', width=600, height=340)
            max_img_size = (600, 340)
        else:
            # SOP 2: Match Standard ELM format (750x321)
            img_holder = tk.Frame(content_row, bg='#c8e6f5', width=750, height=321)
            max_img_size = (750, 321)
        img_holder.pack(side='left', padx=(20, 15))
        img_holder.pack_propagate(False)
        self._load_and_place_image(img_holder, img_name, max_size=max_img_size)

        # --- RESULT PANEL ---
        if "SOP 1" in title:
            table_frame = tk.Frame(content_row, bg='#0f3460', width=280)
            table_frame.pack(side='right', fill='y', padx=(0, 20))
            table_frame.pack_propagate(False)
            header = tk.Frame(table_frame, bg='#0f3460', height=35)
            header.pack(fill='x')
            header.grid_columnconfigure(0, weight=1)
            header.grid_columnconfigure(1, weight=0)
            tk.Label(header, text="Algorithm", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(header, text="Result", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)
            data = [
                ("Enhanced ELM", "1.9712"),
                ("ANN", "4.7256"),
                ("LSTM", "2.0319"),
            ]
            for algo, val in data:
                row = tk.Frame(table_frame, bg='#0f3460', height=30)
                row.pack(fill='x', pady=1)
                row.grid_columnconfigure(0, weight=1)
                row.grid_columnconfigure(1, weight=0)
                tk.Label(row, text=algo, bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
                tk.Label(row, text=val, bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)
        elif "SOP 2" in title:
            metrics_frame = tk.Frame(content_row, bg='#0f3460', width=280)
            metrics_frame.pack(side='right', fill='y', padx=(0, 20))
            metrics_frame.pack_propagate(False)
            metrics_content = tk.Frame(metrics_frame, bg='#0f3460')
            metrics_content.place(relx=0.5, rely=0.5, anchor='center', width=260)
            tk.Label(metrics_content, text="Metrics:", font=('Segoe UI', 11, 'bold'), bg='#0f3460', fg='#fff').pack(anchor='w', pady=(0,5))
            metrics = [
                ("MSE Range:", "0.19438 - 0.22355"),
                ("Mean MSE:", "0.21177"),
                ("Std MSE:", "0.00641")
            ]
            for lbl, val in metrics:
                row = tk.Frame(metrics_content, bg='#0f3460', height=30)
                row.pack(fill='x', pady=1)
                row.grid_columnconfigure(0, weight=1)
                row.grid_columnconfigure(1, weight=0)
                tk.Label(row, text=lbl, bg='#0f3460', fg='#fff', font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, sticky='w', padx=5)
                tk.Label(row, text=val, bg='#0f3460', fg='#fff', font=('Segoe UI', 9)).grid(row=0, column=1, sticky='e', padx=5)
        # SOP 3: only image

    def show_model_comparison(self):
        """Show bar graph comparison between Standard ELM and Enhanced ELM"""
        # Check if both models have been trained
        if self.current_model_standard is None:
            messagebox.showwarning("Warning", "Please run Standard ELM forecast first!")
            return
        
        if self.current_model_enhanced is None:
            messagebox.showwarning("Warning", "Please run Enhanced ELM forecast first!")
            return
        
        if self.standard_metrics is None or self.enhanced_metrics is None:
            messagebox.showwarning("Warning", "Both models must be trained to compare!")
            return
        
        # Calculate prediction errors for std dev
        y_pred_standard = self.current_model_standard.predict(self.X_test)
        pred_standard_original = self.scaler_y.inverse_transform(y_pred_standard.reshape(-1, 1)).flatten()
        y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
        standard_errors = y_test_original - pred_standard_original
        standard_std = np.std(standard_errors)
        
        y_pred_enhanced = self.current_model_enhanced.predict(self.X_test)
        pred_enhanced_original = self.scaler_y.inverse_transform(y_pred_enhanced.reshape(-1, 1)).flatten()
        enhanced_errors = y_test_original - pred_enhanced_original
        enhanced_std = np.std(enhanced_errors)
        
        # Prepare data for comparison
        metrics = ['R² Score', 'RMSE', 'MSE', 'MAE', 'Std Dev']
        standard_values = [
            self.standard_accuracy if self.standard_accuracy is not None else 0,
            self.standard_metrics['RMSE'],
            self.standard_metrics['MSE'],
            self.standard_metrics['MAE'],
            standard_std
        ]
        enhanced_values = [
            self.enhanced_accuracy if self.enhanced_accuracy is not None else 0,
            self.enhanced_metrics['RMSE'],
            self.enhanced_metrics['MSE'],
            self.enhanced_metrics['MAE'],
            enhanced_std
        ]
        
        # Create comparison window
        comparison_window = tk.Toplevel(self.root)
        comparison_window.title("Model Comparison: Standard ELM vs Enhanced ELM")
        comparison_window.geometry("800x600")
        comparison_window.configure(bg='#1a1a2e')
        comparison_window.transient(self.root)
        
        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#1a1a2e')
        ax.set_facecolor('#1a1a2e')
        
        x = np.arange(len(metrics))
        width = 0.35
        
        # Create bars
        bars1 = ax.bar(x - width/2, standard_values, width, label='Standard ELM', 
                      color='#00d9ff', alpha=0.8)
        bars2 = ax.bar(x + width/2, enhanced_values, width, label='Enhanced ELM', 
                      color='#e94560', alpha=0.8)
        
        # Customize the plot
        ax.set_xlabel('Metrics', fontsize=12, color='white', fontweight='bold')
        ax.set_ylabel('Values', fontsize=12, color='white', fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, color='white', fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, color='white', fontsize=10)
        ax.tick_params(colors='white')
        ax.legend(fontsize=10, facecolor='#16213e', edgecolor='white', labelcolor='white')
        ax.grid(True, alpha=0.3, color='gray', linestyle='--')
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}',
                       ha='center', va='bottom', color='white', fontsize=8, fontweight='bold')
        
        # Adjust layout
        plt.tight_layout()
        
        # Embed in tkinter window
        canvas = FigureCanvasTkAgg(fig, comparison_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Close button
        close_btn_frame = tk.Frame(comparison_window, bg='#1a1a2e')
        close_btn_frame.pack(pady=10)
        
        close_btn = tk.Button(
            close_btn_frame,
            text="Close",
            command=comparison_window.destroy,
            font=('Segoe UI', 10, 'bold'),
            bg='#e94560',
            fg='#ffffff',
            activebackground='#cc0000',
            activeforeground='#ffffff',
            relief='flat',
            cursor='hand2',
            width=15,
            height=2
        )
        close_btn.pack()

    def classify_heat_index(self, hi):
        if hi < 27: return "Normal", "#00ff88"
        elif hi < 33: return "Caution", "#ffcc00"
        elif hi < 42: return "Extreme Caution", "#ff9500"
        elif hi < 52: return "Danger", "#ff4444"
        else: return "Extreme Danger", "#cc0000"

def main():
    root = tk.Tk()
    app = HeatIndexForecastingSystem(root)
    root.mainloop()

if __name__ == "__main__":
    main()