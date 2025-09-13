"""Command-line interface for the AI Knowledge Graph Builder."""

import click
import logging
from pathlib import Path
from typing import List
import json
from rich.console import Console
from rich.table import Table
from rich.progress import track

from src.knowledge_graph import KnowledgeGraphBuilder

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
console = Console()


@click.group()
def cli():
    """AI Knowledge Graph Builder - Transform text into interactive knowledge graphs."""
    pass


@cli.command()
@click.option('--input', '-i', 'input_path', required=True, 
              help='Input file or directory path')
@click.option('--output', '-o', default='knowledge_graph.html',
              help='Output file path for visualization')
@click.option('--format', '-f', default='html',
              type=click.Choice(['html', 'json', 'graphml', '3d']),
              help='Output format')
@click.option('--max-files', '-m', type=int,
              help='Maximum number of files to process')
def build(input_path: str, output: str, format: str, max_files: int):
    """Build a knowledge graph from documents."""
    console.print("[bold green]AI Knowledge Graph Builder[/bold green]")
    console.print(f"Processing: {input_path}")
    
    # Initialize builder
    kg_builder = KnowledgeGraphBuilder()
    
    # Get files to process
    input_path = Path(input_path)
    if input_path.is_file():
        files = [input_path]
    else:
        files = list(input_path.glob('**/*'))
        files = [f for f in files if f.is_file() and f.suffix in ['.txt', '.pdf', '.docx', '.md']]
        
        if max_files:
            files = files[:max_files]
    
    console.print(f"Found {len(files)} files to process")
    
    # Process files
    with console.status("[bold green]Processing documents...") as status:
        results = kg_builder.process_documents([str(f) for f in files])
    
    # Get insights
    insights = kg_builder.get_insights()
    
    # Display summary
    table = Table(title="Knowledge Graph Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    
    table.add_row("Total Entities", str(insights['total_nodes']))
    table.add_row("Total Relationships", str(insights['total_edges']))
    table.add_row("Graph Density", f"{insights['density']:.4f}")
    table.add_row("Connected Components", str(insights['connected_components']))
    
    console.print(table)
    
    # Save visualization
    if format == 'html':
        kg_builder.visualize(output)
    elif format == '3d':
        kg_builder.graph_visualizer.create_3d_visualization(kg_builder.graph, output)
    elif format == 'json':
        kg_builder.export_graph(output, format='json')
    elif format == 'graphml':
        kg_builder.export_graph(output, format='graphml')
    
    console.print(f"[green]✓[/green] Output saved to: {output}")


@cli.command()
@click.option('--url', '-u', required=True, help='URL to scrape')
@click.option('--output', '-o', default='web_knowledge_graph.html',
              help='Output file path')
@click.option('--depth', '-d', type=int, default=1,
              help='Crawl depth (not implemented in basic version)')
def scrape(url: str, output: str, depth: int):
    """Build a knowledge graph from a website."""
    console.print(f"[bold green]Scraping URL:[/bold green] {url}")
    
    # Initialize builder
    kg_builder = KnowledgeGraphBuilder()
    
    # Process URL
    try:
        from src.utils.document_processor import DocumentProcessor
        processor = DocumentProcessor()
        text = processor.extract_text_from_url(url)
        
        # Process the text
        result = kg_builder.process_text(text, source=url)
        
        # Visualize
        kg_builder.visualize(output)
        
        console.print(f"[green]✓[/green] Knowledge graph saved to: {output}")
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")


@cli.command()
@click.option('--graph', '-g', 'graph_path', required=True,
              help='Path to saved knowledge graph (JSON format)')
@click.option('--question', '-q', required=True,
              help='Question to ask about the knowledge graph')
def query(graph_path: str, question: str):
    """Query a knowledge graph using natural language."""
    console.print("[bold green]Knowledge Graph Query Engine[/bold green]")
    
    # Load graph
    kg_builder = KnowledgeGraphBuilder()
    kg_builder.load_graph(graph_path)
    
    # Query
    console.print(f"\n[cyan]Question:[/cyan] {question}")
    answer = kg_builder.query(question)
    console.print(f"\n[green]Answer:[/green] {answer}")


@cli.command()
@click.option('--graph', '-g', 'graph_path', required=True,
              help='Path to saved knowledge graph')
def analyze(graph_path: str):
    """Analyze a knowledge graph and show insights."""
    console.print("[bold green]Knowledge Graph Analysis[/bold green]")
    
    # Load graph
    kg_builder = KnowledgeGraphBuilder()
    kg_builder.load_graph(graph_path)
    
    # Get insights
    insights = kg_builder.get_insights()
    
    # Display entity distribution
    console.print("\n[bold]Entity Distribution:[/bold]")
    entity_table = Table()
    entity_table.add_column("Entity Type", style="cyan")
    entity_table.add_column("Count", style="magenta")
    
    for entity_type, count in insights['entity_distribution'].items():
        entity_table.add_row(entity_type, str(count))
    
    console.print(entity_table)
    
    # Display top entities
    console.print("\n[bold]Most Connected Entities:[/bold]")
    connection_table = Table()
    connection_table.add_column("Entity", style="cyan")
    connection_table.add_column("Centrality Score", style="magenta")
    
    for entity_info in insights['most_connected_entities'][:10]:
        entity_name = entity_info['entity'].split('_')[0]
        score = f"{entity_info['centrality']:.4f}"
        connection_table.add_row(entity_name, score)
    
    console.print(connection_table)
    
    # Display relationship distribution
    console.print("\n[bold]Relationship Types:[/bold]")
    rel_table = Table()
    rel_table.add_column("Relationship Type", style="cyan")
    rel_table.add_column("Count", style="magenta")
    
    for rel_type, count in insights['relationship_distribution'].items():
        rel_table.add_row(rel_type, str(count))
    
    console.print(rel_table)


@cli.command()
@click.option('--text', '-t', required=True, help='Text to process')
@click.option('--output', '-o', default='quick_graph.html',
              help='Output file path')
def quick(text: str, output: str):
    """Quickly create a knowledge graph from text."""
    console.print("[bold green]Quick Knowledge Graph[/bold green]")
    
    # Initialize builder
    kg_builder = KnowledgeGraphBuilder()
    
    # Process text
    result = kg_builder.process_text(text)
    
    # Display results
    console.print(f"Extracted {len(result['entities'])} entities")
    console.print(f"Found {len(result['relationships'])} relationships")
    
    # Visualize
    kg_builder.visualize(output)
    console.print(f"[green]✓[/green] Visualization saved to: {output}")


@cli.command()
def demo():
    """Run a demo with Crossover Support content."""
    sample_text = """
    Crossover Support is a comprehensive help center for applicants, managers, customers, and partners of Crossover.
    The support portal provides assistance for various aspects including Payoneer and Paychex FAQs, Partner FAQs, 
    WorkSmart installation and troubleshooting, tax forms requirements, background check processes, and job applications.
    
    Key support categories include:
    - Applicants can find help with job applications, onboarding, and application extensions
    - Managers and Customers have access to dashboard assistance, internal resources, and team management tools
    - Partners can access dashboard support, billing information, and getting started guides
    - WorkSmart users can find installation guides, troubleshooting tips for macOS and Windows, and login error solutions
    
    Common issues addressed include:
    - Payoneer account management, including withdrawals, bank changes, and prepaid card issues
    - Time tracking with non-billable timecards and idle timecard conversions
    - Tax form requirements and invoice submissions
    - Background check processes and address verification
    - WorkSmart errors like "No team assigned", offline mode, and installation failures
    
    The platform also supports various integrations:
    - JIRA for metrics configuration
    - Zendesk for customer support metrics
    - Salesforce for sales metrics
    - Active Directory for authentication
    
    For managers, the dashboard provides features like team performance reports, Gemba walks for productivity review,
    team room creation and management, and contractor oversight capabilities.
    """
    
    console.print("[bold green]Running Demo[/bold green]")
    console.print("\n[bold]Sample Text:[/bold]")
    console.print(sample_text)
    
    # Initialize builder
    kg_builder = KnowledgeGraphBuilder()
    
    # Process text
    result = kg_builder.process_text(sample_text, source="demo")
    
    # Display extracted entities
    console.print(f"\n[bold]Extracted {len(result['entities'])} entities:[/bold]")
    entity_table = Table()
    entity_table.add_column("Entity", style="cyan")
    entity_table.add_column("Type", style="magenta")
    
    for entity in result['entities'][:10]:
        entity_table.add_row(entity['text'], entity['label'])
    
    console.print(entity_table)
    
    # Display relationships
    console.print(f"\n[bold]Found {len(result['relationships'])} relationships:[/bold]")
    rel_table = Table()
    rel_table.add_column("Source", style="cyan")
    rel_table.add_column("Relationship", style="yellow")
    rel_table.add_column("Target", style="magenta")
    
    for rel in result['relationships'][:10]:
        rel_table.add_row(rel['source'], rel['type'], rel['target'])
    
    console.print(rel_table)
    
    # Save visualization
    kg_builder.visualize("crossover_support_graph.html")
    console.print("\n[green]✓[/green] Demo visualization saved to: crossover_support_graph.html")
    
    # Save 3D visualization
    kg_builder.graph_visualizer.create_3d_visualization(kg_builder.graph, "crossover_support_3d.html")
    console.print("[green]✓[/green] 3D visualization saved to: crossover_support_3d.html")
    
    # Save JSON for querying
    kg_builder.export_graph("crossover_support.json", format="json")
    console.print("[green]✓[/green] Graph data saved to: crossover_support.json")


if __name__ == '__main__':
    cli()
