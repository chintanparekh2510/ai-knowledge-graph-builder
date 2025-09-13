"""Interactive graph visualization using Pyvis and NetworkX."""

import networkx as nx
from pyvis.network import Network
import plotly.graph_objects as go
import json
from typing import Dict, Any, Optional, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class GraphVisualizer:
    """Create interactive visualizations of knowledge graphs."""
    
    def __init__(self):
        """Initialize the graph visualizer."""
        self.color_map = {
            'Person': '#FF6B6B',
            'Organization': '#4ECDC4',
            'Location': '#45B7D1',
            'Date': '#F7DC6F',
            'Concept': '#BB8FCE',
            'Product': '#52BE80',
            'Event': '#F8B739',
            'Default': '#95A5A6'
        }
        
    def visualize(self, graph: nx.Graph, output_path: str, 
                  layout: str = "force", 
                  width: str = "100%", 
                  height: str = "750px",
                  physics: bool = True,
                  filter_nodes: Optional[List[str]] = None):
        """Create an interactive HTML visualization of the graph.
        
        Args:
            graph: NetworkX graph
            output_path: Path to save the HTML file
            layout: Layout algorithm (force, hierarchical, circular)
            width: Width of the visualization
            height: Height of the visualization
            physics: Enable physics simulation
            filter_nodes: Optional list of node types to include
        """
        # Create Pyvis network
        net = Network(width=width, height=height, directed=False, notebook=False)
        
        # Configure physics
        if physics:
            net.force_atlas_2based()
            net.show_buttons(filter_=['physics', 'nodes', 'edges'])
        
        # Add nodes
        for node_id, node_data in graph.nodes(data=True):
            label = node_data.get('label', 'Default')
            
            # Skip if filtering is enabled and node type not in filter
            if filter_nodes and label not in filter_nodes:
                continue
                
            # Prepare node properties
            node_props = {
                'id': node_id,
                'label': node_data.get('text', node_id),
                'title': self._create_node_tooltip(node_id, node_data),
                'color': self.color_map.get(label, self.color_map['Default']),
                'size': 20 + (graph.degree(node_id) * 2),  # Size based on degree
                'group': label
            }
            
            net.add_node(node_props['id'], **node_props)
        
        # Add edges
        for source, target, edge_data in graph.edges(data=True):
            # Skip if nodes were filtered out
            if filter_nodes:
                source_label = graph.nodes[source].get('label', 'Default')
                target_label = graph.nodes[target].get('label', 'Default')
                if source_label not in filter_nodes or target_label not in filter_nodes:
                    continue
            
            edge_props = {
                'title': self._create_edge_tooltip(edge_data),
                'value': edge_data.get('weight', 1),
                'label': edge_data.get('type', ''),
                'arrows': 'to' if edge_data.get('directed', False) else None
            }
            
            net.add_edge(source, target, **edge_props)
        
        # Set layout
        if layout == "hierarchical":
            net.options.layout = {
                'hierarchical': {
                    'direction': 'UD',
                    'sortMethod': 'directed'
                }
            }
        
        # Save visualization
        net.save_graph(output_path)
        logger.info(f"Interactive visualization saved to {output_path}")
        
        # Also create a static image version
        self._create_static_visualization(graph, output_path.replace('.html', '.png'))
    
    def _create_node_tooltip(self, node_id: str, node_data: Dict) -> str:
        """Create HTML tooltip for nodes.
        
        Args:
            node_id: Node identifier
            node_data: Node attributes
            
        Returns:
            HTML string for tooltip
        """
        tooltip = f"<b>{node_data.get('text', node_id)}</b><br>"
        tooltip += f"Type: {node_data.get('label', 'Unknown')}<br>"
        tooltip += f"Confidence: {node_data.get('confidence', 1.0):.2f}<br>"
        
        if 'sources' in node_data:
            tooltip += f"Sources: {len(node_data['sources'])}<br>"
            
        return tooltip
    
    def _create_edge_tooltip(self, edge_data: Dict) -> str:
        """Create HTML tooltip for edges.
        
        Args:
            edge_data: Edge attributes
            
        Returns:
            HTML string for tooltip
        """
        tooltip = f"<b>Relationship: {edge_data.get('type', 'related')}</b><br>"
        tooltip += f"Weight: {edge_data.get('weight', 1)}<br>"
        tooltip += f"Confidence: {edge_data.get('confidence', 1.0):.2f}"
        
        return tooltip
    
    def _create_static_visualization(self, graph: nx.Graph, output_path: str):
        """Create a static visualization using matplotlib.
        
        Args:
            graph: NetworkX graph
            output_path: Path to save the image
        """
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 8))
            
            # Create layout
            pos = nx.spring_layout(graph, k=1, iterations=50)
            
            # Draw nodes by type
            for label, color in self.color_map.items():
                nodes = [n for n, d in graph.nodes(data=True) if d.get('label') == label]
                if nodes:
                    nx.draw_networkx_nodes(graph, pos, nodelist=nodes, 
                                         node_color=color, label=label, 
                                         node_size=300, alpha=0.8)
            
            # Draw edges
            nx.draw_networkx_edges(graph, pos, alpha=0.5)
            
            # Draw labels
            labels = {n: d.get('text', n)[:20] + '...' if len(d.get('text', n)) > 20 else d.get('text', n) 
                     for n, d in graph.nodes(data=True)}
            nx.draw_networkx_labels(graph, pos, labels, font_size=8)
            
            plt.legend()
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Static visualization saved to {output_path}")
            
        except Exception as e:
            logger.warning(f"Could not create static visualization: {e}")
    
    def create_3d_visualization(self, graph: nx.Graph, output_path: str):
        """Create a 3D visualization using Plotly.
        
        Args:
            graph: NetworkX graph
            output_path: Path to save the HTML file
        """
        # Get 3D layout
        pos = nx.spring_layout(graph, dim=3, k=1, iterations=50)
        
        # Extract node positions
        node_x = []
        node_y = []
        node_z = []
        node_text = []
        node_color = []
        
        for node, (x, y, z) in pos.items():
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            node_data = graph.nodes[node]
            node_text.append(node_data.get('text', node))
            node_color.append(self.color_map.get(node_data.get('label', 'Default'), '#95A5A6'))
        
        # Create node trace
        node_trace = go.Scatter3d(
            x=node_x, y=node_y, z=node_z,
            mode='markers+text',
            text=node_text,
            textposition="top center",
            marker=dict(
                size=10,
                color=node_color,
                line=dict(width=2)
            )
        )
        
        # Extract edge positions
        edge_x = []
        edge_y = []
        edge_z = []
        
        for edge in graph.edges():
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_z.extend([z0, z1, None])
        
        # Create edge trace
        edge_trace = go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(width=2, color='#888'),
            hoverinfo='none'
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace])
        
        fig.update_layout(
            title="3D Knowledge Graph Visualization",
            showlegend=False,
            scene=dict(
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                zaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
            ),
            margin=dict(l=0, r=0, b=0, t=40)
        )
        
        # Save to HTML
        fig.write_html(output_path)
        logger.info(f"3D visualization saved to {output_path}")
    
    def export_for_gephi(self, graph: nx.Graph, output_path: str):
        """Export graph in GEXF format for Gephi.
        
        Args:
            graph: NetworkX graph
            output_path: Path to save the GEXF file
        """
        nx.write_gexf(graph, output_path)
        logger.info(f"Graph exported for Gephi to {output_path}")
    
    def create_dashboard(self, graph: nx.Graph, insights: Dict[str, Any], output_path: str):
        """Create a dashboard with multiple visualizations.
        
        Args:
            graph: NetworkX graph
            insights: Dictionary of graph insights
            output_path: Path to save the dashboard
        """
        import plotly.subplots as sp
        
        # Create subplots
        fig = sp.make_subplots(
            rows=2, cols=2,
            subplot_titles=('Entity Distribution', 'Top Connected Entities', 
                          'Relationship Types', 'Graph Metrics'),
            specs=[[{"type": "pie"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "indicator"}]]
        )
        
        # Entity distribution pie chart
        entity_dist = insights.get('entity_distribution', {})
        fig.add_trace(
            go.Pie(labels=list(entity_dist.keys()), values=list(entity_dist.values())),
            row=1, col=1
        )
        
        # Top connected entities bar chart
        top_entities = insights.get('most_connected_entities', [])[:10]
        fig.add_trace(
            go.Bar(
                x=[e['centrality'] for e in top_entities],
                y=[e['entity'].split('_')[0] for e in top_entities],
                orientation='h'
            ),
            row=1, col=2
        )
        
        # Relationship types bar chart
        rel_dist = insights.get('relationship_distribution', {})
        fig.add_trace(
            go.Bar(x=list(rel_dist.keys()), y=list(rel_dist.values())),
            row=2, col=1
        )
        
        # Graph metrics
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=insights.get('total_nodes', 0),
                title={"text": "Total Nodes"},
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Knowledge Graph Dashboard",
            showlegend=False,
            height=800
        )
        
        # Save dashboard
        fig.write_html(output_path)
        logger.info(f"Dashboard saved to {output_path}")
