import os
import sys
import json
import sqlite3
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
    QLabel, QFileDialog, QHeaderView, QSplitter, QMenu, QButtonGroup
)
from PyQt6.QtGui import QColor, QFont, QAction
from PyQt6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

def calc_greeks(S, K, T, r, sigma, option_type="call"):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0, 0.0, 0.0, 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100
    return round(delta, 2), round(gamma, 4), round(theta, 3), round(vega, 3)

def calc_max_pain(df):
    strikes = df["strike"].values
    if len(strikes) == 0:
        return 0.0
    min_pain = float("inf")
    max_pain_strike = strikes[0]
    for s in strikes:
        call_pain = np.sum(np.maximum(0, s - df["strike"]) * df["openInterest_c"])
        put_pain = np.sum(np.maximum(0, df["strike"] - s) * df["openInterest_p"])
        total = call_pain + put_pain
        if total < min_pain:
            min_pain = total
            max_pain_strike = s
    return float(max_pain_strike)

def classify_oi_buildup(price_chg, oi_chg, opt_type="call"):
    if price_chg == 0 or oi_chg == 0:
        return "Neutral", "#64748b"

    if price_chg > 0 and oi_chg > 0:
        # Long Buildup: Bullish for Call, Bearish for Put
        color = "#16a34a" if opt_type == "call" else "#dc2626"
        return "Long Buildup", color

    if price_chg < 0 and oi_chg > 0:
        # Short Buildup: Strong Bearish for Call, Strong Bullish for Put
        color = "#dc2626" if opt_type == "call" else "#16a34a"
        return "Short Buildup", color

    if price_chg > 0 and oi_chg < 0:
        # Short Covering: Weak Bullish for Call, Weak Bearish for Put
        color = "#22c55e" if opt_type == "call" else "#f87171"
        return "Short Covering", color

    # price_chg < 0 and oi_chg < 0 -> Long Unwinding / Liquidation
    # Weak Bearish for Call, Weak Bullish for Put
    color = "#f87171" if opt_type == "call" else "#22c55e"
    return "Long Unwinding", color

def classify_combined_strike_bias(call_sig, put_sig):
    # Exact 4 high-conviction pairs from "Analyzing CALL & PUT sides together"
    bearish_pairs = {
        ("Short Buildup", "Short Covering"),
        ("Long Unwinding", "Long Buildup"),
    }
    bullish_pairs = {
        ("Short Covering", "Short Buildup"),
        ("Long Buildup", "Long Unwinding"),
    }

    if (call_sig, put_sig) in bullish_pairs:
        return "STRONG BULLISH", "#16a34a", "#dcfce7"
    if (call_sig, put_sig) in bearish_pairs:
        return "STRONG BEARISH", "#dc2626", "#fee2e2"

    # Secondary alignment when both sides lean the same direction
    bullish_calls = {"Long Buildup", "Short Covering"}
    bullish_puts = {"Short Buildup", "Long Unwinding"}
    bearish_calls = {"Short Buildup", "Long Unwinding"}
    bearish_puts = {"Long Buildup", "Short Covering"}

    if call_sig in bullish_calls and put_sig in bullish_puts:
        return "Bullish", "#16a34a", None
    if call_sig in bearish_calls and put_sig in bearish_puts:
        return "Bearish", "#dc2626", None

    return "Neutral", "#64748b", None

class PayoffCanvas(FigureCanvas):
    def __init__(self):
        self.fig = Figure(figsize=(10, 2.3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.dark_mode = False
        super().__init__(self.fig)
        self.plot_placeholder()

    def set_theme(self, dark_mode):
        self.dark_mode = dark_mode
        self.plot_placeholder()

    def plot_placeholder(self):
        self.ax.clear()
        bg = "#161a23" if self.dark_mode else "#f8fafc"
        fig_bg = "#12151c" if self.dark_mode else "#ffffff"
        fg = "#94a3b8" if self.dark_mode else "#64748b"
        border = "#252b3b" if self.dark_mode else "#e2e8f0"

        self.fig.patch.set_facecolor(fig_bg)
        self.ax.set_facecolor(bg)
        self.ax.text(
            0.5, 0.5,
            "Click any Call or Put row in the table above to view its Profit & Loss Chart",
            color=fg, ha="center", va="center", fontsize=10.5, transform=self.ax.transAxes
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color(border)
        self.draw()

    def plot_payoff(self, ticker, exp, strike, premium, opt_type, spot):
        self.ax.clear()
        bg = "#161a23" if self.dark_mode else "#ffffff"
        fig_bg = "#12151c" if self.dark_mode else "#ffffff"
        fg = "#e2e8f0" if self.dark_mode else "#1e293b"
        sub_fg = "#94a3b8" if self.dark_mode else "#64748b"
        grid_c = "#252b3b" if self.dark_mode else "#e2e8f0"

        self.fig.patch.set_facecolor(fig_bg)
        self.ax.set_facecolor(bg)

        low = min(spot, strike) * 0.80
        high = max(spot, strike) * 1.20
        prices = np.linspace(low, high, 300)

        if opt_type == "call":
            pnl = (np.maximum(0, prices - strike) - premium) * 100
            breakeven = strike + premium
            title = f"Long {ticker} {exp} ${strike:.2f} Call  |  Premium: ${premium:.2f} (${premium*100:,.0f}/contract)  |  Breakeven: ${breakeven:.2f}"
        else:
            pnl = (np.maximum(0, strike - prices) - premium) * 100
            breakeven = strike - premium
            title = f"Long {ticker} {exp} ${strike:.2f} Put  |  Premium: ${premium:.2f} (${premium*100:,.0f}/contract)  |  Breakeven: ${breakeven:.2f}"

        self.ax.axhline(0, color="#94a3b8", linestyle="--", linewidth=1)
        self.ax.axvline(spot, color="#0284c7", linestyle=":", linewidth=1.4, label=f"Spot (${spot:.2f})")
        self.ax.axvline(breakeven, color="#d97706", linestyle="--", linewidth=1.2, label=f"Breakeven (${breakeven:.2f})")

        self.ax.plot(prices, pnl, color=fg, linewidth=1.8)
        self.ax.fill_between(prices, pnl, 0, where=(pnl >= 0), color="#16a34a", alpha=0.20, interpolate=True)
        self.ax.fill_between(prices, pnl, 0, where=(pnl < 0), color="#dc2626", alpha=0.20, interpolate=True)

        self.ax.set_title(title, color=fg, fontsize=10, fontweight="bold", pad=8)
        self.ax.set_xlabel("Underlying Price at Expiration ($)", color=sub_fg, fontsize=9)
        self.ax.set_ylabel("P&L per Contract ($)", color=sub_fg, fontsize=9)
        self.ax.tick_params(colors=sub_fg, labelsize=8.5)
        self.ax.grid(True, color=grid_c, linestyle="-", linewidth=0.6)
        for spine in self.ax.spines.values():
            spine.set_color(grid_c)
        leg = self.ax.legend(loc="upper left", facecolor=bg, edgecolor=grid_c, fontsize=8.5)
        for text in leg.get_texts():
            text.set_color(fg)

        self.fig.tight_layout()
        self.draw()
class OptionChainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OptionCharts Desktop Clone")
        self.resize(1540, 880)

        self.dark_mode = False
        self.view_mode = "straddle"
        self.init_db()
        self.spot_price = 0.0
        self.current_df = pd.DataFrame()
        self.visible_df = pd.DataFrame()

        self.optional_cols = {
            "IV": False,
            "Delta": False,
            "Gamma": False,
            "Theta": False,
            "Vega": False
        }

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(10)
        layout.setContentsMargins(18, 14, 18, 14)

        # Row 1: Market status + Ticker Search + API Keys Toggle + Dark Mode
        status_bar = QHBoxLayout()
        self.feed_badge = QLabel("● Market Data: Yahoo (15m)")
        self.feed_badge.setStyleSheet("color: #d97706; font-weight: bold; font-size: 12px;")

        self.ticker_input = QLineEdit("TSLA")
        self.ticker_input.setFixedWidth(90)
        self.ticker_input.setPlaceholderText("Ticker...")
        self.ticker_input.returnPressed.connect(self.load_ticker)

        self.load_btn = QPushButton("Search")
        self.load_btn.clicked.connect(self.load_ticker)

        self.api_toggle_btn = QPushButton("API Keys")
        self.api_toggle_btn.setCheckable(True)
        self.api_toggle_btn.clicked.connect(self.toggle_api_bar)

        self.theme_btn = QPushButton("Dark Mode")
        self.theme_btn.clicked.connect(self.toggle_theme)

        status_bar.addWidget(self.feed_badge)
        status_bar.addSpacing(15)
        status_bar.addWidget(QLabel("Symbol:"))
        status_bar.addWidget(self.ticker_input)
        status_bar.addWidget(self.load_btn)
        status_bar.addStretch()
        status_bar.addWidget(self.api_toggle_btn)
        status_bar.addWidget(self.theme_btn)
        layout.addLayout(status_bar)

        # Collapsible Alpaca API Key Bar
        self.api_widget = QWidget()
        api_bar = QHBoxLayout(self.api_widget)
        api_bar.setContentsMargins(0, 0, 0, 0)
        cfg = self.load_config()
        self.alpaca_key = QLineEdit(cfg.get("key", os.getenv("APCA_API_KEY_ID", "")))
        self.alpaca_key.setPlaceholderText("Alpaca API Key ID")
        self.alpaca_key.setFixedWidth(250)

        self.alpaca_secret = QLineEdit(cfg.get("secret", os.getenv("APCA_API_SECRET_KEY", "")))
        self.alpaca_secret.setPlaceholderText("Alpaca Secret Key")
        self.alpaca_secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.alpaca_secret.setFixedWidth(250)

        self.save_api_btn = QPushButton("Connect Alpaca Live")
        self.save_api_btn.clicked.connect(self.save_and_reload)

        api_bar.addWidget(QLabel("Alpaca Live Feed:"))
        api_bar.addWidget(self.alpaca_key)
        api_bar.addWidget(self.alpaca_secret)
        api_bar.addWidget(self.save_api_btn)
        api_bar.addStretch()
        self.api_widget.setVisible(False)
        layout.addWidget(self.api_widget)
        # Row 2: Page Title ("Tesla (TSLA) Option Chain") + Spot & Max Pain Summary
        title_bar = QHBoxLayout()
        self.title_label = QLabel("Tesla (TSLA) Option Chain")
        self.title_label.setFont(QFont("Segoe UI", 17, QFont.Weight.Bold))

        self.stats_label = QLabel("Spot: --  |  Call OI: --  |  Put OI: --  |  P/C: --  |  Max Pain: --")
        self.stats_label.setFont(QFont("Segoe UI", 10))

        title_bar.addWidget(self.title_label)
        title_bar.addStretch()
        title_bar.addWidget(self.stats_label)
        layout.addLayout(title_bar)

        # Row 3: OptionCharts Control Toolbar
        ctrl_bar = QHBoxLayout()
        ctrl_bar.setSpacing(8)

        self.exp_combo = QComboBox()
        self.exp_combo.setFixedWidth(185)
        self.exp_combo.currentIndexChanged.connect(self.load_chain)

        self.strike_filter = QComboBox()
        self.strike_filter.addItems(["±3 strikes", "±6 strikes", "±12 strikes", "±24 strikes", "All"])
        self.strike_filter.currentIndexChanged.connect(self.render_table)

        self.straddle_btn = QPushButton("Straddle View")
        self.straddle_btn.setCheckable(True)
        self.straddle_btn.setChecked(True)
        self.list_btn = QPushButton("List View")
        self.list_btn.setCheckable(True)

        view_group = QButtonGroup(self)
        view_group.addButton(self.straddle_btn)
        view_group.addButton(self.list_btn)
        self.straddle_btn.clicked.connect(lambda: self.set_view_mode("straddle"))
        self.list_btn.clicked.connect(lambda: self.set_view_mode("list"))

        self.cols_btn = QPushButton("⚙ Columns ▾")
        self.cols_menu = QMenu(self)
        for col_name in self.optional_cols:
            act = QAction(col_name, self, checkable=True)
            act.setChecked(False)
            act.triggered.connect(lambda checked, name=col_name: self.toggle_column(name, checked))
            self.cols_menu.addAction(act)
        self.cols_btn.setMenu(self.cols_menu)

        self.export_btn = QPushButton("↓ Download")
        self.export_btn.clicked.connect(self.export_csv)

        ctrl_bar.addWidget(QLabel("Expiration Date"))
        ctrl_bar.addWidget(self.exp_combo)
        ctrl_bar.addSpacing(6)
        ctrl_bar.addWidget(QLabel("Strikes"))
        ctrl_bar.addWidget(self.strike_filter)
        ctrl_bar.addSpacing(6)
        ctrl_bar.addWidget(self.straddle_btn)
        ctrl_bar.addWidget(self.list_btn)
        ctrl_bar.addSpacing(6)
        ctrl_bar.addWidget(self.cols_btn)
        ctrl_bar.addWidget(self.export_btn)
        ctrl_bar.addStretch()
        layout.addLayout(ctrl_bar)

        self.subtitle_label = QLabel("Showing results...")
        self.subtitle_label.setFont(QFont("Segoe UI", 10))
        layout.addWidget(self.subtitle_label)

        # Calls | Puts Super-Header Banner
        self.super_header = QWidget()
        sh_layout = QHBoxLayout(self.super_header)
        sh_layout.setContentsMargins(0, 4, 0, 2)
        self.calls_banner = QLabel("Calls")
        self.calls_banner.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.calls_banner.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))

        self.puts_banner = QLabel("Puts")
        self.puts_banner.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.puts_banner.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))

        sh_layout.addWidget(self.calls_banner, 1)
        sh_layout.addSpacing(95)
        sh_layout.addWidget(self.puts_banner, 1)
        layout.addWidget(self.super_header)

        # Splitter: Option Chain Table + Bottom Payoff Chart
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.table = QTableWidget(0, 17)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)
        self.table.cellClicked.connect(self.on_cell_clicked)

        self.payoff_canvas = PayoffCanvas()
        splitter.addWidget(self.table)
        splitter.addWidget(self.payoff_canvas)
        splitter.setSizes([560, 230])
        layout.addWidget(splitter)

        self.apply_theme()
        self.load_ticker()
    def apply_theme(self):
        if self.dark_mode:
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #12151c; color: #e2e8f0; font-family: 'Segoe UI'; }
                QLineEdit, QComboBox, QPushButton {
                    background-color: #1e2330; border: 1px solid #2d3548; padding: 5px 10px; border-radius: 5px; color: #f8fafc;
                }
                QPushButton:checked { background-color: #2563eb; border-color: #3b82f6; font-weight: bold; }
                QPushButton:hover { background-color: #2b3346; }
                QTableWidget { background-color: #161a23; gridline-color: #252b3b; border: 1px solid #252b3b; font-size: 12px; }
                QHeaderView::section { background-color: #1e2330; color: #cbd5e1; padding: 7px; border: none; border-bottom: 1px solid #2d3548; font-weight: bold; }
            """)
            self.subtitle_label.setStyleSheet("color: #94a3b8;")
            self.stats_label.setStyleSheet("color: #94a3b8; font-weight: bold;")
            self.theme_btn.setText("Light Mode")
        else:
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #ffffff; color: #0f172a; font-family: 'Segoe UI'; }
                QLineEdit, QComboBox, QPushButton {
                    background-color: #ffffff; border: 1px solid #cbd5e1; padding: 5px 10px; border-radius: 5px; color: #0f172a;
                }
                QPushButton:checked { background-color: #e2e8f0; border-color: #94a3b8; font-weight: bold; }
                QPushButton:hover { background-color: #f1f5f9; }
                QTableWidget { background-color: #ffffff; gridline-color: #e2e8f0; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 12px; }
                QHeaderView::section { background-color: #f8fafc; color: #0f172a; padding: 7px; border: none; border-bottom: 1px solid #cbd5e1; font-weight: bold; }
            """)
            self.subtitle_label.setStyleSheet("color: #64748b;")
            self.stats_label.setStyleSheet("color: #475569; font-weight: bold;")
            self.theme_btn.setText("Dark Mode")

        self.payoff_canvas.set_theme(self.dark_mode)
        if not self.current_df.empty:
            self.render_table()

    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.apply_theme()

    def toggle_api_bar(self):
        self.api_widget.setVisible(self.api_toggle_btn.isChecked())

    def set_view_mode(self, mode):
        self.view_mode = mode
        self.super_header.setVisible(mode == "straddle")
        self.render_table()

    def toggle_column(self, name, checked):
        self.optional_cols[name] = checked
        self.render_table()

    def load_config(self):
        if os.path.exists("config.json"):
            try:
                with open("config.json", "r") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def save_and_reload(self):
        with open("config.json", "w") as f:
            json.dump({
                "key": self.alpaca_key.text().strip(),
                "secret": self.alpaca_secret.text().strip()
            }, f)
        self.load_ticker()
    def init_db(self):
        self.conn = sqlite3.connect("oi_history.db")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS oi_snapshots (
                contract_symbol TEXT,
                snap_date TEXT,
                open_interest INTEGER,
                PRIMARY KEY (contract_symbol, snap_date)
            )
        """)
        self.conn.commit()

    def get_oi_change(self, symbol, current_oi, fallback_prior_oi=None):
        today = datetime.now().strftime("%Y-%m-%d")
        cur = self.conn.cursor()
        cur.execute(
            "SELECT open_interest FROM oi_snapshots WHERE contract_symbol=? AND snap_date < ? ORDER BY snap_date DESC LIMIT 1",
            (symbol, today)
        )
        row = cur.fetchone()
        if not row and fallback_prior_oi is not None:
            cur.execute(
                "INSERT OR IGNORE INTO oi_snapshots (contract_symbol, snap_date, open_interest) VALUES (?, '1970-01-01', ?)",
                (symbol, int(fallback_prior_oi))
            )
            prior_oi = int(fallback_prior_oi)
        else:
            prior_oi = int(row[0]) if row else int(current_oi)

        cur.execute(
            "INSERT OR REPLACE INTO oi_snapshots (contract_symbol, snap_date, open_interest) VALUES (?, ?, ?)",
            (symbol, today, int(current_oi))
        )
        self.conn.commit()
        return int(current_oi - prior_oi)

    def fetch_cboe_oi_baseline(self, symbol):
        url = "/".join(["https:/", "https://cboe.com", "api", "global", "delayed_quotes", "options", f"{symbol}.json"])
        baseline = {}
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            if resp.status_code == 200:
                for opt in resp.json().get("data", {}).get("options", []):
                    sym, oi = opt.get("option"), opt.get("open_interest")
                    if sym and oi is not None:
                        baseline[sym] = int(oi)
        except Exception:
            pass
        return baseline

    def fetch_alpaca_contracts_oi(self, symbol, exp_date):
        key, secret = self.alpaca_key.text().strip(), self.alpaca_secret.text().strip()
        if not key or not secret:
            return {}
        headers = {"Accept": "application/json", "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        url = "/".join(["https:/", "paper-api.alpaca.markets", "v2", "options", "contracts"])
        params = {"underlying_symbols": symbol, "expiration_date": exp_date, "limit": 1000}
        contracts_oi = {}
        try:
            while True:
                resp = requests.get(url, headers=headers, params=params, timeout=10)
                if resp.status_code != 200:
                    break
                data = resp.json()
                for c in data.get("option_contracts", []):
                    if c.get("symbol") and c.get("open_interest") is not None:
                        contracts_oi[c["symbol"]] = int(c["open_interest"])
                token = data.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
        except Exception:
            pass
        return contracts_oi

    def fetch_alpaca_snapshots(self, symbol, exp_date):
        key, secret = self.alpaca_key.text().strip(), self.alpaca_secret.text().strip()
        if not key or not secret:
            return {}, "No Keys"
        headers = {"Accept": "application/json", "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        url = "/".join(["https:/", "data.alpaca.markets", "v1beta1", "options", "snapshots", symbol])
        params = {"feed": "indicative", "expiration_date": exp_date, "limit": 1000}
        snapshots = {}
        try:
            while True:
                resp = requests.get(url, headers=headers, params=params, timeout=10)
                if resp.status_code != 200:
                    return {}, f"HTTP {resp.status_code}"
                data = resp.json()
                snapshots.update(data.get("snapshots", {}))
                token = data.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
        except Exception:
            return {}, "Conn Err"
        return snapshots, "OK"
    def load_ticker(self):
        symbol = self.ticker_input.text().strip().upper()
        if not symbol:
            return
        self.stock = yf.Ticker(symbol)
        try:
            info = self.stock.fast_info
            self.spot_price = float(info["lastPrice"])
        except Exception:
            hist = self.stock.history(period="1d")
            self.spot_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0

        try:
            short_name = self.stock.info.get("shortName", symbol)
        except Exception:
            short_name = symbol
        self.title_label.setText(f"{short_name} ({symbol}) Option Chain")

        self.exp_combo.blockSignals(True)
        self.exp_combo.clear()
        today = datetime.now().date()
        for exp in self.stock.options:
            dt = datetime.strptime(exp, "%Y-%m-%d").date()
            dte = (dt - today).days
            tag = "(m)" if (dt.weekday() == 4 and 15 <= dt.day <= 21) else "(w)"
            self.exp_combo.addItem(f"{exp}{tag}  ({dte} DTE)", exp)
        self.exp_combo.blockSignals(False)
        self.load_chain()

    def load_chain(self):
        exp = self.exp_combo.currentData()
        symbol = self.ticker_input.text().strip().upper()
        if not exp:
            return

        chain = self.stock.option_chain(exp)
        alpaca_data, status = self.fetch_alpaca_snapshots(symbol, exp)
        alpaca_oi_map = self.fetch_alpaca_contracts_oi(symbol, exp)
        cboe_oi_map = self.fetch_cboe_oi_baseline(symbol)

        if alpaca_data:
            self.feed_badge.setText("● Market Data: Alpaca Live")
            self.feed_badge.setStyleSheet("color: #16a34a; font-weight: bold; font-size: 12px;")
        else:
            lbl = f"● Market Data: Yahoo ({status})" if status != "No Keys" else "● Market Data: Options 15-min Delayed"
            self.feed_badge.setText(lbl)
            self.feed_badge.setStyleSheet("color: #d97706; font-weight: bold; font-size: 12px;")

        def enrich_side(df_side):
            df_side = df_side.copy()
            df_side["delta_api"] = np.nan
            df_side["prior_oi_fallback"] = np.nan
            for idx, row in df_side.iterrows():
                sym = row["contractSymbol"]
                yahoo_oi = int(row["openInterest"]) if pd.notna(row["openInterest"]) else 0
                df_side.at[idx, "prior_oi_fallback"] = cboe_oi_map.get(sym, yahoo_oi)
                if sym in alpaca_oi_map:
                    df_side.at[idx, "openInterest"] = alpaca_oi_map[sym]
                if alpaca_data and sym in alpaca_data:
                    snap = alpaca_data[sym]
                    q, t, g = snap.get("latestQuote") or {}, snap.get("latestTrade") or {}, snap.get("greeks") or {}
                    if q.get("bp") is not None:
                        df_side.at[idx, "bid"] = float(q["bp"])
                    if q.get("ap") is not None:
                        df_side.at[idx, "ask"] = float(q["ap"])
                    if t.get("p") is not None:
                        df_side.at[idx, "lastPrice"] = float(t["p"])
                    if snap.get("impliedVolatility") is not None:
                        df_side.at[idx, "impliedVolatility"] = float(snap["impliedVolatility"])
                    if g.get("delta") is not None:
                        df_side.at[idx, "delta_api"] = float(g["delta"])
            return df_side

        calls = enrich_side(chain.calls)
        puts = enrich_side(chain.puts)

        dte = max((datetime.strptime(exp, "%Y-%m-%d").date() - datetime.now().date()).days, 1)
        merged = pd.merge(calls, puts, on="strike", suffixes=("_c", "_p"), how="outer").sort_values("strike")
        merged["T"] = dte / 365.0
        merged["r"] = 0.042
        self.current_df = merged.fillna({
            "openInterest_c": 0, "openInterest_p": 0, "volume_c": 0, "volume_p": 0,
            "bid_c": 0, "ask_c": 0, "lastPrice_c": 0, "change_c": 0, "impliedVolatility_c": 0,
            "bid_p": 0, "ask_p": 0, "lastPrice_p": 0, "change_p": 0, "impliedVolatility_p": 0
        })

        tot_c_oi = int(self.current_df["openInterest_c"].sum())
        tot_p_oi = int(self.current_df["openInterest_p"].sum())
        pc_ratio = (tot_p_oi / tot_c_oi) if tot_c_oi > 0 else 0.0
        max_pain = calc_max_pain(self.current_df)
        self.stats_label.setText(
            f"Spot: ${self.spot_price:,.2f}  |  Call OI: {tot_c_oi:,}  |  Put OI: {tot_p_oi:,}  |  P/C: {pc_ratio:.2f}  |  Max Pain: ${max_pain:,.2f}"
        )
        self.render_table()

    def render_table(self):
        df = self.current_df.copy()
        if df.empty:
            return

        symbol = self.ticker_input.text().strip().upper()
        exp_text = self.exp_combo.currentText().split()[0]
        mode = self.strike_filter.currentText()
        self.subtitle_label.setText(f"Showing results for {symbol}, {exp_text}, calls & puts, strikes {mode}")

        if mode.startswith("±") and self.spot_price > 0:
            n = int(mode.split()[0].replace("±", ""))
            atm_idx = (df["strike"] - self.spot_price).abs().idxmin()
            pos = df.index.get_loc(atm_idx)
            df = df.iloc[max(0, pos - n): min(len(df), pos + n + 1)]

        self.visible_df = df.reset_index(drop=True)
        opt_keys = [k for k, v in self.optional_cols.items() if v]

        if self.view_mode == "list":
            self.render_list_view(opt_keys)
            return

        base_call_headers = ["Call Signal"] + opt_keys + ["Price Chg", "OI Chg", "Last Price", "Open Interest", "Volume", "Bid", "Mid", "Ask"]
        base_put_headers = ["Bid", "Mid", "Ask", "Volume", "Open Interest", "Last Price", "OI Chg", "Price Chg"] + list(reversed(opt_keys)) + ["Put Signal"]
        headers = base_call_headers + ["Strike ↑", "Strike Bias"] + base_put_headers
        strike_col = len(base_call_headers)
        bias_col = strike_col + 1

        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(self.visible_df))

        itm_bg = QColor("#172538") if self.dark_mode else QColor("#eef6f0")
        strike_bg = QColor("#1e293b") if self.dark_mode else QColor("#f8fafc")

        for row_idx, r in self.visible_df.iterrows():
            strike = r["strike"]
            c_d, c_g, c_t, c_v = calc_greeks(self.spot_price, strike, r["T"], r["r"], r["impliedVolatility_c"], "call")
            p_d, p_g, p_t, p_v = calc_greeks(self.spot_price, strike, r["T"], r["r"], r["impliedVolatility_p"], "put")
            if pd.notna(r.get("delta_api_c")):
                c_d = r["delta_api_c"]
            if pd.notna(r.get("delta_api_p")):
                p_d = r["delta_api_p"]

            c_sym, p_sym = r.get("contractSymbol_c", ""), r.get("contractSymbol_p", "")
            c_fb = r["prior_oi_fallback_c"] if pd.notna(r.get("prior_oi_fallback_c")) else None
            p_fb = r["prior_oi_fallback_p"] if pd.notna(r.get("prior_oi_fallback_p")) else None
            c_oi_chg = self.get_oi_change(c_sym, r["openInterest_c"], c_fb) if isinstance(c_sym, str) and c_sym else 0
            p_oi_chg = self.get_oi_change(p_sym, r["openInterest_p"], p_fb) if isinstance(p_sym, str) and p_sym else 0

            c_sig_text, c_sig_color = classify_oi_buildup(r["change_c"], c_oi_chg, "call")
            p_sig_text, p_sig_color = classify_oi_buildup(r["change_p"], p_oi_chg, "put")
            bias_text, bias_fg, bias_bg = classify_combined_strike_bias(c_sig_text, p_sig_text)

            c_opt_map = {"IV": f"{r['impliedVolatility_c']*100:.1f}%", "Delta": f"{c_d:.2f}", "Gamma": f"{c_g:.4f}", "Theta": f"{c_t:.3f}", "Vega": f"{c_v:.3f}"}
            p_opt_map = {"IV": f"{r['impliedVolatility_p']*100:.1f}%", "Delta": f"{p_d:.2f}", "Gamma": f"{p_g:.4f}", "Theta": f"{p_t:.3f}", "Vega": f"{p_v:.3f}"}

            c_mid = (r["bid_c"] + r["ask_c"]) / 2.0
            p_mid = (r["bid_p"] + r["ask_p"]) / 2.0

            call_vals = [c_sig_text] + [c_opt_map[k] for k in opt_keys] + [
                f"{r['change_c']:+.2f}", f"{c_oi_chg:+d}", f"{r['lastPrice_c']:.2f}",
                f"{int(r['openInterest_c']):,}", f"{int(r['volume_c']):,}",
                f"{r['bid_c']:.2f}", f"{c_mid:.2f}", f"{r['ask_c']:.2f}"
            ]
            put_vals = [
                f"{r['bid_p']:.2f}", f"{p_mid:.2f}", f"{r['ask_p']:.2f}",
                f"{int(r['volume_p']):,}", f"{int(r['openInterest_p']):,}",
                f"{r['lastPrice_p']:.2f}", f"{p_oi_chg:+d}", f"{r['change_p']:+.2f}"
            ] + [p_opt_map[k] for k in reversed(opt_keys)] + [p_sig_text]

            vals = call_vals + [f"{strike:.2f}", bias_text] + put_vals
            c_chg_idx = 1 + len(opt_keys)
            p_chg_idx = len(vals) - len(opt_keys) - 2
            chg_indices = {c_chg_idx, c_chg_idx + 1, p_chg_idx - 1, p_chg_idx}

            for col_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                if col_idx == 0:
                    item.setForeground(QColor(c_sig_color))
                    item.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                elif col_idx == len(vals) - 1:
                    item.setForeground(QColor(p_sig_color))
                    item.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                elif col_idx in chg_indices:
                    num = float(val.replace("+", ""))
                    if num > 0:
                        item.setForeground(QColor("#16a34a"))
                    elif num < 0:
                        item.setForeground(QColor("#dc2626"))

                if col_idx == strike_col:
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                    item.setBackground(strike_bg)
                elif col_idx == bias_col:
                    item.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                    item.setForeground(QColor(bias_fg))
                    if bias_bg and not self.dark_mode:
                        item.setBackground(QColor(bias_bg))
                    elif bias_bg and self.dark_mode:
                        item.setBackground(QColor("#143326" if "BULLISH" in bias_text else "#3b181d"))
                    else:
                        item.setBackground(strike_bg)
                elif col_idx < strike_col and strike < self.spot_price:
                    item.setBackground(itm_bg)
                elif col_idx > bias_col and strike > self.spot_price:
                    item.setBackground(itm_bg)

                self.table.setItem(row_idx, col_idx, item)
        # Custom column widths: wide for Signal/Bias labels, compact for numeric columns
        header = self.table.horizontalHeader()
        for col_idx, col_name in enumerate(headers):
            if col_name in ("Call Signal", "Put Signal"):
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
                self.table.setColumnWidth(col_idx, 118)
            elif col_name == "Strike Bias":
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
                self.table.setColumnWidth(col_idx, 128)
            elif col_name == "Strike ↑":
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
                self.table.setColumnWidth(col_idx, 76)
            else:
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Stretch)

    def render_list_view(self, opt_keys):
        headers = ["Type", "Strike", "Signal", "Bid", "Mid", "Ask", "Last Price", "Price Chg", "Volume", "Open Interest", "OI Chg"] + opt_keys
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        rows = []
        for _, r in self.visible_df.iterrows():
            strike = r["strike"]
            for side, sfx in [("Call", "_c"), ("Put", "_p")]:
                d, g, t, v = calc_greeks(self.spot_price, strike, r["T"], r["r"], r[f"impliedVolatility{sfx}"], side.lower())
                sym = r.get(f"contractSymbol{sfx}", "")
                fb = r[f"prior_oi_fallback{sfx}"] if pd.notna(r.get(f"prior_oi_fallback{sfx}")) else None
                oi_chg = self.get_oi_change(sym, r[f"openInterest{sfx}"], fb) if isinstance(sym, str) and sym else 0
                sig_text, sig_color = classify_oi_buildup(r[f"change{sfx}"], oi_chg, side.lower())
                mid = (r[f"bid{sfx}"] + r[f"ask{sfx}"]) / 2.0
                opt_map = {
                    "IV": f"{r[f'impliedVolatility{sfx}']*100:.1f}%",
                    "Delta": f"{d:.2f}",
                    "Gamma": f"{g:.4f}",
                    "Theta": f"{t:.3f}",
                    "Vega": f"{v:.3f}"
                }
                rows.append((sig_color, [
                    side, f"{strike:.2f}", sig_text, f"{r[f'bid{sfx}']:.2f}", f"{mid:.2f}", f"{r[f'ask{sfx}']:.2f}",
                    f"{r[f'lastPrice{sfx}']:.2f}", f"{r[f'change{sfx}']:+.2f}", f"{int(r[f'volume{sfx}']):,}",
                    f"{int(r[f'openInterest{sfx}']):,}", f"{oi_chg:+d}"
                ] + [opt_map[k] for k in opt_keys]))

        self.table.setRowCount(len(rows))
        for r_i, (sig_color, row_vals) in enumerate(rows):
            for c_i, val in enumerate(row_vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c_i == 2:
                    item.setForeground(QColor(sig_color))
                    item.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                elif c_i in (7, 10):
                    num = float(val.replace("+", ""))
                    if num > 0:
                        item.setForeground(QColor("#16a34a"))
                    elif num < 0:
                        item.setForeground(QColor("#dc2626"))
                if c_i == 1:
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                self.table.setItem(r_i, c_i, item)
        header = self.table.horizontalHeader()
        for col_idx, col_name in enumerate(headers):
            if col_name == "Signal":
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
                self.table.setColumnWidth(col_idx, 125)
            elif col_name in ("Type", "Strike"):
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Fixed)
                self.table.setColumnWidth(col_idx, 72)
            else:
                header.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Stretch)

    def on_cell_clicked(self, row, col):
        if self.visible_df.empty:
            return
        ticker = self.ticker_input.text().strip().upper()
        exp = self.exp_combo.currentData()

        if self.view_mode == "list":
            r = self.visible_df.iloc[row // 2]
            strike = float(r["strike"])
            side = "call" if row % 2 == 0 else "put"
            sfx = "_c" if side == "call" else "_p"
            mid = (r[f"bid{sfx}"] + r[f"ask{sfx}"]) / 2.0
            premium = mid if mid > 0 else float(r[f"lastPrice{sfx}"])
            self.payoff_canvas.plot_payoff(ticker, exp, strike, premium, side, self.spot_price)
            return

        opt_count = sum(1 for v in self.optional_cols.values() if v)
        strike_col = opt_count + 9
        bias_col = strike_col + 1
        if col in (strike_col, bias_col):
            return
        r = self.visible_df.iloc[row]
        strike = float(r["strike"])
        if col < strike_col:
            mid = (r["bid_c"] + r["ask_c"]) / 2.0
            premium = mid if mid > 0 else float(r["lastPrice_c"])
            self.payoff_canvas.plot_payoff(ticker, exp, strike, premium, "call", self.spot_price)
        else:
            mid = (r["bid_p"] + r["ask_p"]) / 2.0
            premium = mid if mid > 0 else float(r["lastPrice_p"])
            self.payoff_canvas.plot_payoff(ticker, exp, strike, premium, "put", self.spot_price)

    def export_csv(self):
        if self.current_df.empty:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Option Chain CSV", f"{self.ticker_input.text()}_chain.csv", "CSV Files (*.csv)")
        if path:
            self.current_df.to_csv(path, index=False)
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = OptionChainApp()
    win.show()
    sys.exit(app.exec())
