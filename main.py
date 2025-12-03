import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from PIL import Image, ImageTk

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

    def setup_standard_results(self, parent):
        """Setup Standard ELM results panel"""
        container = tk.Frame(parent, bg='#16213e')
        container.pack(fill='both', expand=True, padx=20, pady=20)

        # Forecast Display
        self.create_standard_forecast_display(container)

        # SOP Tabs
        style = ttk.Style()
        style.configure('SOP.TNotebook', background='#16213e', borderwidth=0)
        style.configure(
            'SOP.TNotebook.Tab',
            background='#0f3460',
            foreground='#ffffff',
            padding=[15, 8],
            font=('Segoe UI', 9, 'bold')
        )
        style.map(
            'SOP.TNotebook.Tab',
            background=[('selected', '#e94560')],
            foreground=[('selected', '#ffffff')]
        )

        self.standard_notebook = ttk.Notebook(container, style='SOP.TNotebook')
        self.standard_notebook.pack(fill='both', expand=True)

        self.standard_sop1_frame = tk.Frame(self.standard_notebook, bg='#0f3460')
        self.standard_notebook.add(self.standard_sop1_frame, text='SOP 1')

        self.standard_sop2_frame = tk.Frame(self.standard_notebook, bg='#0f3460')
        self.standard_notebook.add(self.standard_sop2_frame, text='SOP 2')

        self.standard_sop3_frame = tk.Frame(self.standard_notebook, bg='#0f3460')
        self.standard_notebook.add(self.standard_sop3_frame, text='SOP 3')

        self.populate_standard_sop_tabs()

    def setup_enhanced_results(self, parent):
        """Setup Enhanced ELM results panel"""
        container = tk.Frame(parent, bg='#16213e')
        container.pack(fill='both', expand=True, padx=20, pady=20)

        # Forecast Display
        self.create_enhanced_forecast_display(container)

        # SOP Tabs
        style = ttk.Style()
        style.configure('SOP.TNotebook', background='#16213e', borderwidth=0)
        style.configure(
            'SOP.TNotebook.Tab',
            background='#0f3460',
            foreground='#ffffff',
            padding=[15, 8],
            font=('Segoe UI', 9, 'bold')
        )
        style.map(
            'SOP.TNotebook.Tab',
            background=[('selected', '#e94560')],
            foreground=[('selected', '#ffffff')]
        )

        self.enhanced_notebook = ttk.Notebook(container, style='SOP.TNotebook')
        self.enhanced_notebook.pack(fill='both', expand=True)

        self.enhanced_sop1_frame = tk.Frame(self.enhanced_notebook, bg='#0f3460')
        self.enhanced_notebook.add(self.enhanced_sop1_frame, text='SOP 1')

        self.enhanced_sop2_frame = tk.Frame(self.enhanced_notebook, bg='#0f3460')
        self.enhanced_notebook.add(self.enhanced_sop2_frame, text='SOP 2')

        self.enhanced_sop3_frame = tk.Frame(self.enhanced_notebook, bg='#0f3460')
        self.enhanced_notebook.add(self.enhanced_sop3_frame, text='SOP 3')

        self.populate_enhanced_sop_tabs()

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
        ).pack(side='left')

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
        ).pack(side='left')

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
            text="Accuracy: --",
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
            text="Accuracy: --",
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
            model.fit(self.X_train, self.y_train)
            self.current_model_standard = model

            y_pred = model.predict(self.X_test)
            pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
            
            # Calculate metrics
            self.standard_metrics = calculate_all_metrics(y_test_original, pred_original)
            
            # Calculate accuracy (R² score)
            ss_res = np.sum((y_test_original - pred_original) ** 2)
            ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
            self.standard_accuracy = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            today_prediction = float(pred_original[-1])

            self.update_standard_forecast_display(today_prediction)
            self.update_standard_metrics_display()

            self.standard_status_label.config(
                text=f"✓ Forecast complete\nAccuracy: {self.standard_accuracy*100:.2f}%",
                fg='#00ff88'
            )

            messagebox.showinfo(
                "Success",
                f"Forecasting complete!\n"
                f"Model: Standard ELM\n"
                f"Neurons: {model.hidden_neurons}\n"
                f"Accuracy: {self.standard_accuracy*100:.2f}%\n"
                f"Today's Heat Index: {today_prediction:.1f}°C"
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
            model.fit(self.X_train, self.y_train)
            self.current_model_enhanced = model

            y_pred = model.predict(self.X_test)
            pred_original = self.scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
            y_test_original = self.scaler_y.inverse_transform(self.y_test.reshape(-1, 1)).flatten()
            
            # Calculate metrics
            self.enhanced_metrics = calculate_all_metrics(y_test_original, pred_original)
            
            # Calculate accuracy (R² score)
            ss_res = np.sum((y_test_original - pred_original) ** 2)
            ss_tot = np.sum((y_test_original - np.mean(y_test_original)) ** 2)
            self.enhanced_accuracy = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            today_prediction = float(pred_original[-1])

            self.update_enhanced_forecast_display(today_prediction)
            self.update_enhanced_metrics_display()

            self.enhanced_status_label.config(
                text=f"✓ Forecast complete\nAccuracy: {self.enhanced_accuracy*100:.2f}%",
                fg='#00ff88'
            )

            messagebox.showinfo(
                "Success",
                f"Forecasting complete!\n"
                f"Model: Enhanced ELM\n"
                f"Optimal Neurons: {optimal}\n"
                f"Accuracy: {self.enhanced_accuracy*100:.2f}%\n"
                f"Today's Heat Index: {today_prediction:.1f}°C"
            )

        except Exception as e:
            messagebox.showerror("Error", f"Forecasting failed:\n{str(e)}")
            self.enhanced_status_label.config(text="Forecast failed", fg='#e94560')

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
            self.standard_accuracy_label.config(text=f"Accuracy: {self.standard_accuracy*100:.2f}%")
            self.standard_rmse_label.config(text=f"RMSE: {self.standard_metrics['RMSE']:.4f}")
            self.standard_mse_label.config(text=f"MSE: {self.standard_metrics['MSE']:.4f}")
            self.standard_mae_label.config(text=f"MAE: {self.standard_metrics['MAE']:.4f}")

    def update_enhanced_metrics_display(self):
        """Update Enhanced ELM metrics display"""
        if self.enhanced_metrics and self.enhanced_accuracy is not None:
            self.enhanced_accuracy_label.config(text=f"Accuracy: {self.enhanced_accuracy*100:.2f}%")
            self.enhanced_rmse_label.config(text=f"RMSE: {self.enhanced_metrics['RMSE']:.4f}")
            self.enhanced_mse_label.config(text=f"MSE: {self.enhanced_metrics['MSE']:.4f}")
            self.enhanced_mae_label.config(text=f"MAE: {self.enhanced_metrics['MAE']:.4f}")

    def populate_standard_sop_tabs(self):
        """Populate Standard ELM SOP tabs"""
        self.create_standard_sop1()
        self.create_standard_sop2()
        self.create_standard_sop3()

    def populate_enhanced_sop_tabs(self):
        """Populate Enhanced ELM SOP tabs"""
        self.create_enhanced_sop1()
        self.create_enhanced_sop2()
        self.create_enhanced_sop3()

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
    # Image aspect ratio 640:443 preserved. 
    # Calculation: Max width ~530px to fit table. H = 530*(443/640) = ~366
    def create_standard_sop1(self):
        canvas = tk.Canvas(self.standard_sop1_frame, bg='#0f3460', highlightthickness=0)
        scrollbar = tk.Scrollbar(self.standard_sop1_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#0f3460')

        def update_scroll_region(event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            # Center the content horizontally
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            frame_width = scrollable_frame.winfo_reqwidth()
            if frame_width < canvas_width and canvas_width > 1:
                canvas.coords(canvas_window, canvas_width // 2, 0)
        
        scrollable_frame.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", update_scroll_region)
        canvas_window = canvas.create_window(0, 0, window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        update_scroll_region()

        # Main Center Grid
        scrollable_frame.grid_columnconfigure(0, weight=1)
        scrollable_frame.grid_columnconfigure(1, weight=0)
        scrollable_frame.grid_columnconfigure(2, weight=1)
        scrollable_frame.grid_rowconfigure(0, weight=1)

        container = tk.Frame(scrollable_frame, bg='#0f3460')
        container.grid(row=0, column=1, padx=10, pady=20, sticky='n')

        tk.Label(container, text="Single Layer Algorithms for Heat Index Forecasting", 
                 font=('Segoe UI', 12, 'bold'), bg='#0f3460', fg='#00ff88').pack(pady=(0, 15))

        # Content Grid (Left=Image, Right=Table) - Centered
        content_frame = tk.Frame(container, bg='#0f3460')
        content_frame.pack()

        # --- LEFT: IMAGE (640x443 Ratio) ---
        # Scaled to ~450px width (smaller)
        img_frame = tk.Frame(content_frame, bg='#c8e6f5', width=450, height=310) 
        img_frame.pack(side='left', padx=(0, 15))
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop1_standard.png", max_size=(450, 310))

        # --- RIGHT: TABLE (No borders - matching background) ---
        table_frame = tk.Frame(content_frame, bg='#0f3460', width=280)
        table_frame.pack(side='right', fill='y')
        table_frame.pack_propagate(False)
        
        # Table Header (no border - same background, reduced spacing)
        header = tk.Frame(table_frame, bg='#0f3460', height=35)
        header.pack(fill='x')
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, weight=0)
        tk.Label(header, text="Algorithm", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
        tk.Label(header, text="RMSE", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)

        data = [("ELM", "4.4105"), ("ANN", "3.3238"), ("MLP", "3.1172")]
        for algo, rmse in data:
            row = tk.Frame(table_frame, bg='#0f3460', height=30)
            row.pack(fill='x', pady=1)
            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=0)
            tk.Label(row, text=algo, bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(row, text=rmse, bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # ---------- SOP 2: Side-by-Side (Image Left, Metrics Right) ----------
    # Image aspect ratio 1400:600 preserved.
    # Calculation: Max width ~530px to fit metrics. H = 530*(600/1400) = ~227
    def create_standard_sop2(self):
        canvas = tk.Canvas(self.standard_sop2_frame, bg='#0f3460', highlightthickness=0)
        scrollbar = tk.Scrollbar(self.standard_sop2_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#0f3460')

        def update_scroll_region(event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            # Center the content horizontally
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            frame_width = scrollable_frame.winfo_reqwidth()
            if frame_width < canvas_width and canvas_width > 1:
                canvas.coords(canvas_window, canvas_width // 2, 0)
        
        scrollable_frame.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", update_scroll_region)
        canvas_window = canvas.create_window(0, 0, window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        update_scroll_region()

        scrollable_frame.grid_columnconfigure(0, weight=1)
        scrollable_frame.grid_columnconfigure(1, weight=0)
        scrollable_frame.grid_columnconfigure(2, weight=1)
        scrollable_frame.grid_rowconfigure(0, weight=1)

        container = tk.Frame(scrollable_frame, bg='#0f3460')
        container.grid(row=0, column=1, padx=10, pady=20, sticky='n')

        tk.Label(container, text="ELM Instability Analysis (100 Trials)", 
                 font=('Segoe UI', 12, 'bold'), bg='#0f3460', fg='#00ff88').pack(pady=(0, 15))

        # Content Grid - Centered
        content_frame = tk.Frame(container, bg='#0f3460')
        content_frame.pack()

        # --- LEFT: IMAGE (1400x600 Ratio) - Bigger ---
        img_frame = tk.Frame(content_frame, bg='#c8e6f5', width=750, height=321)
        img_frame.pack(side='left', padx=(0, 15))
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop2_standard.png", max_size=(750, 321))

        # --- RIGHT: METRICS (No borders - matching background, reduced spacing) ---
        metrics_frame = tk.Frame(content_frame, bg='#0f3460', width=280)
        metrics_frame.pack(side='right', fill='y')
        metrics_frame.pack_propagate(False)
        
        # Center the metrics vertically inside the right panel
        metrics_content = tk.Frame(metrics_frame, bg='#0f3460')
        metrics_content.place(relx=0.5, rely=0.5, anchor='center', width=260)

        tk.Label(metrics_content, text="Metrics:", font=('Segoe UI', 11, 'bold'), bg='#0f3460', fg='#fff').pack(anchor='w', pady=(0,5))
        
        metrics = [("MSE Range:", "1.54 - 2.34"), ("Mean MSE:", "1.84214"), ("Std Dev:", "0.14982")]
        for lbl, val in metrics:
            row = tk.Frame(metrics_content, bg='#0f3460', height=30)
            row.pack(fill='x', pady=1)
            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=0)
            tk.Label(row, text=lbl, bg='#0f3460', fg='#fff', font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(row, text=val, bg='#0f3460', fg='#fff', font=('Segoe UI', 9)).grid(row=0, column=1, sticky='e', padx=5)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # ---------- SOP 3: Centered Image ----------
    # Image aspect ratio 1328:630 preserved.
    # Calculation: Fits in 750px width. H = 750*(630/1328) = ~355
    def create_standard_sop3(self):
        canvas = tk.Canvas(self.standard_sop3_frame, bg='#0f3460', highlightthickness=0)
        scrollbar = tk.Scrollbar(self.standard_sop3_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#0f3460')

        def update_scroll_region(event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            # Center the content horizontally
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            frame_width = scrollable_frame.winfo_reqwidth()
            if frame_width < canvas_width and canvas_width > 1:
                canvas.coords(canvas_window, canvas_width // 2, 0)
        
        scrollable_frame.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", update_scroll_region)
        canvas_window = canvas.create_window(0, 0, window=scrollable_frame, anchor="center")
        canvas.configure(yscrollcommand=scrollbar.set)
        update_scroll_region()

        scrollable_frame.grid_columnconfigure(0, weight=1)
        scrollable_frame.grid_columnconfigure(1, weight=0)
        scrollable_frame.grid_columnconfigure(2, weight=1)
        scrollable_frame.grid_rowconfigure(0, weight=1)

        container = tk.Frame(scrollable_frame, bg='#0f3460')
        container.grid(row=0, column=1, padx=20, pady=20, sticky='n')

        tk.Label(container, text="Underfitting and Overfitting in ELM", 
                 font=('Segoe UI', 12, 'bold'), bg='#0f3460', fg='#00ff88').pack(pady=(0, 15))

        # --- IMAGE (Centered) ---
        img_frame = tk.Frame(container, bg='#c8e6f5', width=650, height=310)
        img_frame.pack()
        img_frame.pack_propagate(False)
        self._load_and_place_image(img_frame, "sop3_standard.png", max_size=(650, 310))

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # ---------- ENHANCED SOP (Standardized Centered) ----------
    def create_enhanced_sop1(self):
        self._create_enhanced_generic(self.enhanced_sop1_frame, "sop1_enhanced.png", "Enhanced ELM - SOP 1")
    def create_enhanced_sop2(self):
        self._create_enhanced_generic(self.enhanced_sop2_frame, "sop2_enhanced.png", "Enhanced ELM - SOP 2")
    def create_enhanced_sop3(self):
        self._create_enhanced_generic(self.enhanced_sop3_frame, "sop3_enhanced.png", "Enhanced ELM - SOP 3")

    def _create_enhanced_generic(self, frame, img_name, title):
        for w in frame.winfo_children(): w.destroy()
        import tkinter as tk
        # Use canvas for scrollable content with proper centering
        canvas = tk.Canvas(frame, bg='#0f3460', highlightthickness=0)
        scrollbar = tk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#0f3460')

        def update_scroll_region(event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            frame_width = scrollable_frame.winfo_reqwidth()
            if frame_width < canvas_width and canvas_width > 1:
                canvas.coords(canvas_window, canvas_width // 2, 0)

        scrollable_frame.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", update_scroll_region)
        canvas_window = canvas.create_window(0, 0, window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)

        scrollable_frame.grid_columnconfigure(0, weight=1)
        scrollable_frame.grid_columnconfigure(1, weight=0)
        scrollable_frame.grid_columnconfigure(2, weight=1)
        scrollable_frame.grid_rowconfigure(0, weight=1)

        container = tk.Frame(scrollable_frame, bg='#0f3460')
        container.grid(row=0, column=1, padx=20, pady=20, sticky='n')

        tk.Label(container, text=title, font=('Segoe UI', 12, 'bold'), bg='#0f3460', fg='#00ff88').pack(pady=10)

        # --- Content Row: Image | Table or Metrics --- #
        content_row = tk.Frame(container, bg='#0f3460')
        content_row.pack(fill='both', expand=True)

        # --- IMAGE ---
        if "SOP 1" in title or "SOP 3" in title:
            img_holder = tk.Frame(content_row, bg='#c8e6f5', width=600, height=340)
            max_img_size = (600, 340)
        else:
            img_holder = tk.Frame(content_row, bg='#c8e6f5', width=850, height=364)
            max_img_size = (850, 364)
        img_holder.pack(side='left', padx=(0, 15), pady=10)
        img_holder.pack_propagate(False)
        self._load_and_place_image(img_holder, img_name, max_size=max_img_size)

        # --- RESULT PANEL ---
        if "SOP 1" in title:
            table_frame = tk.Frame(content_row, bg='#0f3460', width=280)
            table_frame.pack(side='right', fill='y')
            table_frame.pack_propagate(False)
            header = tk.Frame(table_frame, bg='#0f3460', height=35)
            header.pack(fill='x')
            header.grid_columnconfigure(0, weight=1)
            header.grid_columnconfigure(1, weight=0)
            tk.Label(header, text="Algorithm", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff').grid(row=0, column=0, sticky='w', padx=5)
            tk.Label(header, text="Result", font=('Segoe UI', 10, 'bold'), bg='#0f3460', fg='#fff', width=8).grid(row=0, column=1, sticky='e', padx=5)
            data = [
                ("EnhancedELM", "1.9712"),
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
            metrics_frame.pack(side='right', fill='y')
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
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        update_scroll_region()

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