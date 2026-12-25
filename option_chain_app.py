import sys
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
    QLabel, QFileDialog, QHeaderView
)
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtCore import Qt


def calc_greeks(S, K, T, r, sigma, option_type="call"):
    if T <= 0 or sigma <= 0:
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


class OptionChainApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Option Chain Viewer (DegenView Style)")
        self.resize(1450, 820)
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #12151c; color: #e2e8f0; font-family: 'Segoe UI'; }
            QLineEdit, QComboBox, QPushButton {
                background-color: #1e2330; border: 1px solid #2d3548; padding: 6px 10px; border-radius: 4px; color: #f8fafc;
            }
            QPushButton:hover { background-color: #2b3346; }
            QTableWidget { background-color: #161a23; gridline-color: #252b3b; border: none; }
            QHeaderView::section { background-color: #1e2330; color: #94a3b8; padding: 6px; border: 1px solid #252b3b; font-weight: bold; }
        """)

        self.init_db()
        self.spot_price = 0.0
        self.current_df = pd.DataFrame()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # Top Bar
        top_bar = QHBoxLayout()
        self.ticker_input = QLineEdit("TSLA")
        self.ticker_input.setFixedWidth(100)
        self.load_btn = QPushButton("Load Ticker")
        self.load_btn.clicked.connect(self.load_ticker)

        self.spot_label = QLabel("Spot: --")
        self.spot_label.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))

        self.exp_combo = QComboBox()
        self.exp_combo.setFixedWidth(220)
        self.exp_combo.currentIndexChanged.connect(self.load_chain)

        self.strike_filter = QComboBox()
        self.strike_filter.addItems(["±12 strikes", "±24 strikes", "±6 strikes", "All"])
        self.strike_filter.currentIndexChanged.connect(self.render_table)

        self.export_btn = QPushButton("Download CSV")
        self.export_btn.clicked.connect(self.export_csv)

        top_bar.addWidget(QLabel("Ticker:"))
        top_bar.addWidget(self.ticker_input)
        top_bar.addWidget(self.load_btn)
        top_bar.addWidget(self.spot_label)
        top_bar.addSpacing(20)
        top_bar.addWidget(QLabel("Expiration:"))
        top_bar.addWidget(self.exp_combo)
        top_bar.addWidget(QLabel("Strikes:"))
        top_bar.addWidget(self.strike_filter)
        top_bar.addStretch()
        top_bar.addWidget(self.export_btn)
        layout.addLayout(top_bar)

        # Straddle Table
        self.headers = [
            "C Delta", "C IV", "C OI", "C OI Chg", "C Vol", "C Chg", "C Bid", "C Ask",
            "STRIKE",
            "P Bid", "P Ask", "P Chg", "P Vol", "P OI Chg", "P OI", "P IV", "P Delta"
        ]
        self.table = QTableWidget(0, len(self.headers))
        self.table.setHorizontalHeaderLabels(self.headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)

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

    def get_oi_change(self, symbol, current_oi):
        today = datetime.now().strftime("%Y-%m-%d")
        cur = self.conn.cursor()
        cur.execute(
            "SELECT open_interest FROM oi_snapshots WHERE contract_symbol=? AND snap_date < ? ORDER BY snap_date DESC LIMIT 1",
            (symbol, today)
        )
        row = cur.fetchone()
        cur.execute(
            "INSERT OR REPLACE INTO oi_snapshots (contract_symbol, snap_date, open_interest) VALUES (?, ?, ?)",
            (symbol, today, int(current_oi))
        )
        self.conn.commit()
        return int(current_oi - row[0]) if row else 0

    def load_ticker(self):
        symbol = self.ticker_input.text().strip().upper()
        if not symbol:
            return
        self.stock = yf.Ticker(symbol)
        hist = self.stock.history(period="1d")
        self.spot_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
        self.spot_label.setText(f"Spot: ${self.spot_price:,.2f}")

        self.exp_combo.blockSignals(True)
        self.exp_combo.clear()
        today = datetime.now().date()
        for exp in self.stock.options:
            dte = (datetime.strptime(exp, "%Y-%m-%d").date() - today).days
            self.exp_combo.addItem(f"{exp} ({dte} DTE)", exp)
        self.exp_combo.blockSignals(False)
        self.load_chain()

    def load_chain(self):
        exp = self.exp_combo.currentData()
        if not exp:
            return
        chain = self.stock.option_chain(exp)
        dte = max((datetime.strptime(exp, "%Y-%m-%d").date() - datetime.now().date()).days, 1)
        T = dte / 365.0
        r = 0.042

        calls = chain.calls.copy()
        puts = chain.puts.copy()
        merged = pd.merge(calls, puts, on="strike", suffixes=("_c", "_p"), how="outer").sort_values("strike")
        merged["T"] = T
        merged["r"] = r
        self.current_df = merged.fillna(0)
        self.render_table()

    def render_table(self):
        df = self.current_df.copy()
        if df.empty:
            return

        mode = self.strike_filter.currentText()
        if mode.startswith("±") and self.spot_price > 0:
            n = int(mode.split()[0].replace("±", ""))
            atm_idx = (df["strike"] - self.spot_price).abs().idxmin()
            pos = df.index.get_loc(atm_idx)
            df = df.iloc[max(0, pos - n): min(len(df), pos + n + 1)]

        self.table.setRowCount(len(df))
        for row_idx, (_, r) in enumerate(df.iterrows()):
            strike = r["strike"]
            c_delta, _, _, _ = calc_greeks(self.spot_price, strike, r["T"], r["r"], r["impliedVolatility_c"], "call")
            p_delta, _, _, _ = calc_greeks(self.spot_price, strike, r["T"], r["r"], r["impliedVolatility_p"], "put")

            c_oi_chg = self.get_oi_change(r["contractSymbol_c"], r["openInterest_c"]) if r["contractSymbol_c"] else 0
            p_oi_chg = self.get_oi_change(r["contractSymbol_p"], r["openInterest_p"]) if r["contractSymbol_p"] else 0

            vals = [
                f"{c_delta:.2f}", f"{r['impliedVolatility_c']*100:.1f}%", f"{int(r['openInterest_c']):,}",
                f"{c_oi_chg:+d}", f"{int(r['volume_c']):,}", f"{r['change_c']:+.2f}",
                f"{r['bid_c']:.2f}", f"{r['ask_c']:.2f}",
                f"{strike:.2f}",
                f"{r['bid_p']:.2f}", f"{r['ask_p']:.2f}", f"{r['change_p']:+.2f}",
                f"{int(r['volume_p']):,}", f"{p_oi_chg:+d}", f"{int(r['openInterest_p']):,}",
                f"{r['impliedVolatility_p']*100:.1f}%", f"{p_delta:.2f}"
            ]

            for col_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col_idx == 8:
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                    item.setBackground(QColor("#1e293b"))
                elif col_idx < 8 and strike < self.spot_price:
                    item.setBackground(QColor("#172538"))  # ITM Call tint
                elif col_idx > 8 and strike > self.spot_price:
                    item.setBackground(QColor("#172538"))  # ITM Put tint
                self.table.setItem(row_idx, col_idx, item)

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
