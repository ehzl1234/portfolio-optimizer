"""
Streamlit Dashboard for Portfolio Optimization.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.optimizer import PortfolioOptimizer

st.set_page_config(page_title="Portfolio Optimizer", page_icon="💼", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)


# Preset portfolios
PRESETS = {
    "Tech Giants": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
    "Diversified": ["SPY", "TLT", "GLD", "VNQ", "EFA"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB"],
    "Banks": ["JPM", "BAC", "WFC", "GS", "MS"],
    "Healthcare": ["JNJ", "UNH", "PFE", "ABBV", "MRK"]
}


@st.cache_data(ttl=3600)
def optimize_portfolio(symbols: List, period: str):
    optimizer = PortfolioOptimizer(list(symbols), period)
    data = optimizer.fetch_data()
    
    min_vol = optimizer.minimize_volatility()
    max_sharpe = optimizer.maximize_sharpe()
    risk_parity = optimizer.risk_parity()
    
    random_ports = optimizer.random_portfolios(3000)
    efficient = optimizer.efficient_frontier(30)
    
    return data, optimizer, min_vol, max_sharpe, risk_parity, random_ports, efficient


from typing import List


def main():
    st.markdown('<h1 class="main-header">💼 Portfolio Optimizer</h1>', unsafe_allow_html=True)
    st.markdown("Modern Portfolio Theory: Mean-Variance Optimization & Efficient Frontier")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Portfolio selection
    preset = st.sidebar.selectbox("Select Preset", list(PRESETS.keys()))
    symbols = st.sidebar.multiselect(
        "Assets (edit as needed)",
        options=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
                "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "PFE",
                "SPY", "QQQ", "TLT", "GLD", "VNQ", "EFA", "EEM"],
        default=PRESETS[preset]
    )
    
    if len(symbols) < 2:
        st.warning("Please select at least 2 assets.")
        return
    
    period = st.sidebar.selectbox("Historical Period", ["1y", "2y", "3y", "5y"], index=3)
    risk_free = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 10.0, 5.0) / 100
    
    # Optimize
    with st.spinner("Optimizing portfolio..."):
        data, optimizer, min_vol, max_sharpe, risk_parity, random_ports, efficient = \
            optimize_portfolio(tuple(symbols), period)
    
    # Key metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🛡️ Min Volatility")
        st.metric("Expected Return", f"{min_vol.expected_return:.1%}")
        st.metric("Volatility", f"{min_vol.volatility:.1%}")
        st.metric("Sharpe Ratio", f"{min_vol.sharpe_ratio:.2f}")
    
    with col2:
        st.markdown("### 🎯 Max Sharpe")
        st.metric("Expected Return", f"{max_sharpe.expected_return:.1%}")
        st.metric("Volatility", f"{max_sharpe.volatility:.1%}")
        st.metric("Sharpe Ratio", f"{max_sharpe.sharpe_ratio:.2f}")
    
    with col3:
        st.markdown("### ⚖️ Risk Parity")
        st.metric("Expected Return", f"{risk_parity.expected_return:.1%}")
        st.metric("Volatility", f"{risk_parity.volatility:.1%}")
        st.metric("Sharpe Ratio", f"{risk_parity.sharpe_ratio:.2f}")
    
    st.markdown("---")
    
    # Efficient Frontier
    st.subheader("📈 Efficient Frontier")
    
    fig = go.Figure()
    
    # Random portfolios (Monte Carlo)
    fig.add_trace(go.Scatter(
        x=random_ports['volatility'] * 100,
        y=random_ports['return'] * 100,
        mode='markers',
        marker=dict(
            size=3,
            color=random_ports['sharpe'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Sharpe')
        ),
        name='Random Portfolios',
        text=[f"Sharpe: {s:.2f}" for s in random_ports['sharpe']]
    ))
    
    # Efficient frontier line
    if len(efficient) > 0:
        fig.add_trace(go.Scatter(
            x=efficient['volatility'] * 100,
            y=efficient['return'] * 100,
            mode='lines',
            name='Efficient Frontier',
            line=dict(color='red', width=3)
        ))
    
    # Optimal portfolios
    fig.add_trace(go.Scatter(
        x=[min_vol.volatility * 100],
        y=[min_vol.expected_return * 100],
        mode='markers',
        name='Min Volatility',
        marker=dict(size=15, color='green', symbol='star')
    ))
    
    fig.add_trace(go.Scatter(
        x=[max_sharpe.volatility * 100],
        y=[max_sharpe.expected_return * 100],
        mode='markers',
        name='Max Sharpe',
        marker=dict(size=15, color='gold', symbol='star')
    ))
    
    fig.add_trace(go.Scatter(
        x=[risk_parity.volatility * 100],
        y=[risk_parity.expected_return * 100],
        mode='markers',
        name='Risk Parity',
        marker=dict(size=15, color='blue', symbol='star')
    ))
    
    fig.update_layout(
        title="Efficient Frontier - Risk vs Return",
        xaxis_title="Volatility (%)",
        yaxis_title="Expected Return (%)",
        height=500,
        hovermode='closest'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Weights comparison
    st.subheader("📊 Portfolio Weights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Min Volatility**")
        weights_df = pd.DataFrame({
            'Asset': symbols,
            'Weight': [f"{w:.1%}" for w in min_vol.weights]
        })
        st.dataframe(weights_df[weights_df['Weight'] != '0.0%'], hide_index=True)
    
    with col2:
        st.markdown("**Max Sharpe**")
        weights_df = pd.DataFrame({
            'Asset': symbols,
            'Weight': [f"{w:.1%}" for w in max_sharpe.weights]
        })
        st.dataframe(weights_df[weights_df['Weight'] != '0.0%'], hide_index=True)
    
    with col3:
        st.markdown("**Risk Parity**")
        weights_df = pd.DataFrame({
            'Asset': symbols,
            'Weight': [f"{w:.1%}" for w in risk_parity.weights]
        })
        st.dataframe(weights_df[weights_df['Weight'] != '0.0%'], hide_index=True)
    
    # Pie charts
    st.subheader("🥧 Allocation Visualization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_pie = px.pie(
            values=max_sharpe.weights,
            names=symbols,
            title="Max Sharpe Portfolio"
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        fig_pie2 = px.pie(
            values=risk_parity.weights,
            names=symbols,
            title="Risk Parity Portfolio"
        )
        fig_pie2.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie2, use_container_width=True)
    
    # Correlation matrix
    st.subheader("🔗 Correlation Matrix")
    corr = optimizer.returns.corr()
    fig_corr = px.imshow(
        corr,
        labels=dict(color="Correlation"),
        x=symbols,
        y=symbols,
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1
    )
    fig_corr.update_layout(height=400)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    st.markdown("---")
    st.caption("💼 Portfolio Optimizer | Modern Portfolio Theory | Real data from Yahoo Finance")


if __name__ == "__main__":
    main()
