# PPFs-GNN
# A Python Package for Patent Portfolio Factor Synthesis via Graph Neural Networks
# Author: Yuxuan Zhang | Warwick Business School


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pywt
import torch_geometric
import pandas as pd
import numpy as np
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class PatentGraphProcessor:
    """Core class for constructing patent-knowledge graphs and synthesizing PPFs"""

    def __init__(self, patent_data, stock_data, litigation_data):
        """
        Initialize with raw datasets
        :param patent_data: DataFrame with patent metadata
        :param stock_data: DataFrame with stock prices and features
        :param litigation_data: DataFrame with patent litigation records
        """
        self.patent_data = patent_data
        self.stock_data = stock_data
        self.litigation_data = litigation_data
        self.graph = None
        self.ppf_model = None

    def build_knowledge_graph(self):
        """Construct patent-factor-stock knowledge graph"""
        print("Building knowledge graph...")

        # Step 1: Factor node creation
        temporal_factors = self._extract_temporal_factors()
        sectoral_factors = self._extract_sectoral_factors()
        environmental_factors = self._extract_environmental_factors()

        # Step 2: Node feature engineering
        patent_features = self._engineer_patent_features()
        stock_features = self._engineer_stock_features()

        # Step 3: Edge construction
        factor_factor_edges = self._create_factor_similarity_edges(threshold=0.7)
        factor_stock_edges = self._create_regression_based_edges()

        # Step 4: Graph assembly
        node_features = torch.cat([patent_features, stock_features,
                                   temporal_factors, sectoral_factors, environmental_factors], dim=0)

        edge_index = torch.cat([factor_factor_edges, factor_stock_edges], dim=1)

        self.graph = Data(x=node_features, edge_index=edge_index)
        return self.graph

    def train_gnn_model(self, num_epochs=200):
        """Train GNN for PPF synthesis"""
        if self.graph is None:
            raise ValueError("Build knowledge graph first")

        print("Training GNN model...")

        # Define GNN architecture
        class PPFGNN(torch.nn.Module):
            def __init__(self, in_channels, hidden_channels, out_channels):
                super().__init__()
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, out_channels)

            def forward(self, x, edge_index):
                x = self.conv1(x, edge_index).relu()
                x = self.conv2(x, edge_index)
                return x

        class WaveletLayer(nn.Module):
            def __init__(self, wavelet_name='db4', decomp_level=2, learnable=True):
                """
                Wavelet transform layer implementation
                :param wavelet_name: Name of the wavelet basis (default 'db4')
                :param decomp_level: Number of decomposition levels (default 2)
                :param learnable: Whether the wavelet filter can be learned (default True)
                """
                super().__init__()
                self.decomp_level = decomp_level
                self.wavelet_name = wavelet_name

                # Initialize the wavelet filter
                wavelet = pywt.Wavelet(wavelet_name)
                dec_lo = torch.tensor(wavelet.dec_lo, dtype=torch.float32)
                dec_hi = torch.tensor(wavelet.dec_hi, dtype=torch.float32)

                # Register as a learnable parameter or buffer
                if learnable:
                    self.dec_lo = nn.Parameter(dec_lo)
                    self.dec_hi = nn.Parameter(dec_hi)
                else:
                    self.register_buffer('dec_lo', dec_lo)
                    self.register_buffer('dec_hi', dec_hi)

            def forward(self, x):
                """
                 Input: x - Shape (batch_size, seq_len) or (num_nodes, seq_len)
                 Output: Multi-scale features - Shape (batch_size, ((decomp_level + 1) * seq_len))
                """
                # Ensure that the input is a 2D tensor.
                if x.dim() == 1:
                    x = x.unsqueeze(0)

                # Store the coefficients of all scales
                all_coeffs = []

                # Stationary wavelet transform
                for _ in range(self.decomp_level):
                    # Low-frequency approximation coefficient
                    lo = F.conv1d(x.unsqueeze(1),self.dec_lo.view(1, 1, -1),padding=self.dec_lo.size(0) // 2)

                    # High-frequency detail coefficient
                    hi = F.conv1d(x.unsqueeze(1),self.dec_hi.view(1, 1, -1),padding=self.dec_hi.size(0) // 2)

                    # Retain the detail coefficient of the current scale
                    all_coeffs.append(hi.squeeze(1))

                    # Perform the next-level decomposition using the approximate coefficient
                    x = lo.squeeze(1)

                # Add the approximate coefficient of the final scale
                all_coeffs.append(x)

                # Concatenate all coefficients along the feature dimension
                return torch.cat(all_coeffs, dim=1)

            def get_wavelet_filters(self):
                """Return the current wavelet filter"""
                return self.dec_lo.detach().cpu().numpy(), self.dec_hi.detach().cpu().numpy()

        # Define wavelet-GNN hybrid architecture
        class WaveletGNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.wavelet_transform = WaveletLayer()  # Define wavelet layer
                self.gnn = PPFGNN()  # Graph Neural Network

            def forward(self, x, edge_index):
                x = self.wavelet_transform(x)  # Multiscale Feature Extraction
                return self.gnn(x, edge_index)  # Spatial Relationship Modeling

        # Verification of industry-specific factors
        def validate_sectoral_efficacy(ppfs, sectors):
            biotech_idx = (sectors == 'Biotech')
            semi_idx = (sectors == 'Semiconductors')
            hit_ratio_biotech = calculate_hit_ratio(ppfs[biotech_idx])
            hit_ratio_semi = calculate_hit_ratio(ppfs[semi_idx])
            return hit_ratio_biotech, hit_ratio_semi

        # Initialize model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = PPFGNN(in_channels=self.graph.num_features,
                       hidden_channels=128,
                       out_channels=3).to(device)

        # Prepare data
        data = self.graph.to(device)

        # Define tasks
        link_prediction_target = self._create_link_prediction_target()
        node_classification_target = self._create_node_classification_target()

        # Training loop
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)

        for epoch in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            # Link prediction task
            link_pred = model(data.x, data.edge_index)
            link_loss = self._link_prediction_loss(link_pred, link_prediction_target)

            # Node classification task
            node_pred = model(data.x, data.edge_index)
            node_loss = self._node_classification_loss(node_pred, node_classification_target)

            # Combined loss
            total_loss = link_loss + node_loss
            total_loss.backward()
            optimizer.step()

            if epoch % 20 == 0:
                print(f'Epoch {epoch:03d}, Loss: {total_loss.item():.4f}')

        self.ppf_model = model
        return model

    def synthesize_ppfs(self):
        """Extract Patent Portfolio Factors from trained model"""
        if self.ppf_model is None:
            raise ValueError("Train GNN model first")

        print("Synthesizing PPFs...")

        # Get node embeddings
        self.ppf_model.eval()
        with torch.no_grad():
            embeddings = self.ppf_model(self.graph.x, self.graph.edge_index)

        # Extract PPFs
        ppf1 = embeddings[:, 0].cpu().numpy()  # Innovation Density
        ppf2 = embeddings[:, 1].cpu().numpy()  # Litigation Impact
        ppf3 = embeddings[:, 2].cpu().numpy()  # Cross-Industry Spillovers

        return ppf1, ppf2, ppf3

    def backtest_performance(self, ppfs):
        """Backtest PPF-integrated portfolio"""
        print("Running backtest...")

        # Portfolio construction
        portfolio = self._construct_portfolio(ppfs)

        # Performance metrics
        metrics = {
            'RankIC': self._calculate_rank_ic(portfolio),
            'IR': self._calculate_information_ratio(portfolio),
            'MAPE': self._calculate_mape(portfolio),
            'Alpha': self._calculate_alpha(portfolio),
            'MaxDrawdown': self._calculate_max_drawdown(portfolio)
        }

        return metrics

    # ----------------------
    # Internal helper methods
    # ----------------------

    def _extract_temporal_factors(self):
        """Temporal dimension factors (e.g., patent lifespan)"""
        # Implementation details
        return torch.randn(100, 5)  # Placeholder

    def _extract_sectoral_factors(self):
        """Sectoral dimension factors (e.g., IPC classification density)"""
        # Implementation details
        return torch.randn(100, 5)  # Placeholder

    def _extract_environmental_factors(self):
        """Environmental dimension factors (e.g., litigation frequency)"""
        # Implementation details
        return torch.randn(100, 5)  # Placeholder

    def _engineer_patent_features(self):
        """Feature engineering for patent nodes"""
        # Implementation details
        return torch.randn(500, 10)  # Placeholder

    def _engineer_stock_features(self):
        """Feature engineering for stock nodes"""
        # Implementation details
        return torch.randn(300, 8)  # Placeholder

    def _create_factor_similarity_edges(self, threshold=0.7):
        """Create factor-factor edges based on cosine similarity"""
        # Implementation details
        return torch.randint(0, 100, (2, 200))  # Placeholder

    def _create_regression_based_edges(self):
        """Create factor-stock edges based on regression β-coefficients"""
        # Implementation details
        return torch.randint(0, 100, (2, 300))  # Placeholder

    def _create_link_prediction_target(self):
        """Create target for link prediction task"""
        # Implementation details
        return torch.randn(100, 1)  # Placeholder

    def _create_node_classification_target(self):
        """Create target for node classification task"""
        # Implementation details
        return torch.randint(0, 5, (100,))  # Placeholder

    def _link_prediction_loss(self, pred, target):
        """Loss function for link prediction"""
        return torch.nn.functional.binary_cross_entropy_with_logits(pred, target)

    def _node_classification_loss(self, pred, target):
        """Loss function for node classification"""
        return torch.nn.functional.cross_entropy(pred, target)

    def _construct_portfolio(self, ppfs):
        """Construct portfolio based on PPF scores"""
        # Implementation details
        return pd.DataFrame(np.random.rand(100, 5))  # Placeholder

    def _calculate_rank_ic(self, portfolio):
        """Calculate Rank Information Coefficient"""
        return 0.048  # Placeholder

    def _calculate_information_ratio(self, portfolio):
        """Calculate Information Ratio"""
        return 0.53  # Placeholder

    def _calculate_mape(self, portfolio):
        """Calculate Mean Absolute Percentage Error"""
        return 0.29  # Placeholder

    def _calculate_alpha(self, portfolio):
        """Calculate Alpha"""
        return 0.072  # Placeholder

    def _calculate_max_drawdown(self, portfolio):
        """Calculate Maximum Drawdown"""
        return -0.181  # Placeholder


# ======================
# Usage Example
# ======================
if __name__ == "__main__":
    # Load sample data (replace with actual datasets)
    patent_data = pd.read_csv("patent_metadata.csv")
    stock_data = pd.read_csv("stock_prices.csv")
    litigation_data = pd.read_csv("litigation_records.csv")

    # Initialize processor
    processor = PatentGraphProcessor(patent_data, stock_data, litigation_data)

    # Build knowledge graph
    graph = processor.build_knowledge_graph()

    # Train GNN model
    processor.train_gnn_model(num_epochs=200)

    # Synthesize PPFs
    ppf1, ppf2, ppf3 = processor.synthesize_ppfs()

    # Backtest performance
    metrics = processor.backtest_performance((ppf1, ppf2, ppf3))

    print("\n=== Backtest Results ===")
    print(f"RankIC: {metrics['RankIC']:.3f}")
    print(f"IR: {metrics['IR']:.2f}")
    print(f"MAPE: {metrics['MAPE']:.2%}")
    print(f"Alpha: {metrics['Alpha']:.2%}")
    print(f"MaxDrawdown: {metrics['MaxDrawdown']:.2%}")