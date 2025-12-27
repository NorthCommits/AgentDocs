"""
Main CLI entry point for AgentDocs application.
"""

import click
import time
import logging
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.markdown import Markdown
from rich import box

import autogen
from autogen import GroupChat, GroupChatManager, UserProxyAgent

from config import (
    OPENAI_API_KEY, 
    OPENAI_MODEL,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_DEPTH
)
from services.scraper import scrape_url, crawl_documentation
from services.chunker import chunk_text
from services.vector_store import init_vector_store, store_chunks
from urllib.parse import urlparse
from agents.router_agent import create_router_agent
from agents.retriever_agent import create_retriever_agent
from agents.analyst_agent import create_analyst_agent
from agents.synthesizer_agent import create_synthesizer_agent

# Setup logging
log_dir = Path(__file__).parent / "logs"
log_dir.mkdir(exist_ok=True)
logging.basicConfig(
    filename=log_dir / "app.log",
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

console = Console()


def validate_api_key():
    """Validate that OpenAI API key is set."""
    if not OPENAI_API_KEY:
        console.print("[red]Error: OPENAI_API_KEY not found in environment variables.[/red]")
        console.print("\n[yellow]Please create a .env file in the project root with:[/yellow]")
        console.print("[cyan]OPENAI_API_KEY=sk-your-api-key-here[/cyan]\n")
        raise click.Abort()


@click.group()
def cli():
    """AgentDocs - CLI-based documentation Q&A using AutoGen GroupChat."""
    pass


@cli.command()
@click.argument("urls", nargs=-1, required=True)
@click.option("--max-pages", default=DEFAULT_MAX_PAGES, type=int, help="Maximum pages to crawl (default: 100)")
@click.option("--max-depth", default=DEFAULT_MAX_DEPTH, type=int, help="Maximum link depth (default: 3)")
@click.option("--crawl/--no-crawl", default=True, help="Enable/disable recursive crawling (default: enabled)")
def ingest(urls, max_pages, max_depth, crawl):
    """
    Ingest documentation from one or more URLs.
    
    By default, recursively crawls all linked pages. Use --no-crawl to only fetch the specified URLs.
    
    Example: 
      python main.py ingest https://react.dev/learn
      python main.py ingest https://react.dev/learn --max-pages=50 --max-depth=2
      python main.py ingest https://react.dev/learn --no-crawl
    """
    validate_api_key()
    
    total_chunks = 0
    successful_urls = 0
    failed_urls = []
    start_time = time.time()
    
    for idx, seed_url in enumerate(urls, 1):
        if crawl:
            # Crawling mode
            parsed = urlparse(seed_url)
            domain = parsed.netloc
            
            console.print(f"\n[bold blue]📥 Crawling documentation from: {seed_url}[/bold blue]\n")
            console.print("Settings:")
            console.print(f"  • Max pages: {max_pages}")
            console.print(f"  • Max depth: {max_depth}")
            console.print(f"  • Domain: {domain}\n")
            
            try:
                # Crawl documentation
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                    TimeElapsedColumn(),
                    console=console
                ) as progress:
                    crawl_task = progress.add_task(
                        f"[cyan]Crawling pages...", 
                        total=max_pages
                    )
                    
                    # Perform crawl
                    crawled_pages = crawl_documentation(
                        seed_url=seed_url,
                        max_pages=max_pages,
                        max_depth=max_depth
                    )
                    
                    # Process each crawled page
                    for page_idx, page_data in enumerate(crawled_pages):
                        page_url = page_data['url']
                        page_content = page_data['content']
                        page_depth = page_data['depth']
                        
                        # Update progress
                        progress.update(
                            crawl_task, 
                            advance=1,
                            description=f"[cyan]Processing: {page_url[:60]}... (depth {page_depth})"
                        )
                        
                        try:
                            # Chunk text
                            chunks = chunk_text(page_content, page_url)
                            
                            # Store chunks
                            store_chunks(chunks)
                            
                            total_chunks += len(chunks)
                            
                            # Show recent pages (last 5)
                            if page_idx >= len(crawled_pages) - 5:
                                content_size = len(page_content) / 1024
                                console.print(
                                    f"  [green]✓[/green] {page_url} "
                                    f"(depth {page_depth}, {len(chunks)} chunks, {content_size:.1f} KB)"
                                )
                        except Exception as e:
                            logging.warning(f"Error processing {page_url}: {str(e)}")
                            failed_urls.append((page_url, str(e)))
                    
                    progress.update(crawl_task, completed=len(crawled_pages))
                
                successful_urls += 1
                pages_crawled = len(crawled_pages)
                
                # Calculate statistics
                avg_chunks_per_page = total_chunks / pages_crawled if pages_crawled > 0 else 0
                
                console.print(f"\n[bold green]✅ Crawl complete![/bold green]")
                console.print(f"   Pages crawled: {pages_crawled}")
                console.print(f"   Total chunks: {total_chunks:,}")
                console.print(f"   Average chunks per page: {avg_chunks_per_page:.1f}")
                
                elapsed = time.time() - start_time
                minutes = int(elapsed // 60)
                seconds = int(elapsed % 60)
                console.print(f"   Time taken: {minutes}m {seconds}s")
                console.print(f"   Database location: ./data/chroma_db/\n")
                
                # Show summary stats if there were failures
                if failed_urls:
                    console.print(f"[yellow]⚠️  Failed pages: {len(failed_urls)}[/yellow]")
                    if len(failed_urls) <= 10:
                        for failed_url, error in failed_urls:
                            console.print(f"   - {failed_url}: {error[:60]}...")
                    else:
                        console.print(f"   (Showing first 10 of {len(failed_urls)} failures)")
                        for failed_url, error in failed_urls[:10]:
                            console.print(f"   - {failed_url}: {error[:60]}...")
                    console.print()
                
            except Exception as e:
                failed_urls.append((seed_url, str(e)))
                console.print(f"  [red]✗[/red] Failed to crawl {seed_url}: {str(e)}\n")
                logging.error(f"Failed to crawl {seed_url}: {str(e)}")
        
        else:
            # Single-page mode (no crawling)
            console.print(f"\n[bold blue]📥 Ingesting documentation from: {seed_url}[/bold blue]\n")
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TimeElapsedColumn(),
                console=console
            ) as progress:
                task = progress.add_task(f"[cyan]Processing: {seed_url}", total=100)
                
                try:
                    # Fetch content
                    progress.update(task, advance=20, description=f"[cyan]Fetching: {seed_url}")
                    content = scrape_url(seed_url)
                    content_size = len(content) / 1024  # KB
                    
                    # Chunk text
                    progress.update(task, advance=30, description=f"[cyan]Chunking: {seed_url}")
                    chunks = chunk_text(content, seed_url)
                    
                    # Generate embeddings and store
                    progress.update(task, advance=30, description=f"[cyan]Storing: {seed_url}")
                    store_chunks(chunks)
                    
                    # Complete
                    progress.update(task, advance=20, description=f"[green]✓ Completed: {seed_url}")
                    
                    total_chunks += len(chunks)
                    successful_urls += 1
                    
                    console.print(f"  [green]✓[/green] Fetched: {seed_url} ({content_size:.1f} KB)")
                    console.print(f"  [green]✓[/green] Extracted {len(chunks)} chunks")
                    console.print(f"  [green]✓[/green] Stored in vector database\n")
                    
                except Exception as e:
                    failed_urls.append((seed_url, str(e)))
                    console.print(f"  [red]✗[/red] Failed to process {seed_url}: {str(e)}\n")
                    logging.error(f"Failed to ingest {seed_url}: {str(e)}")
    
    # Final summary
    if len(urls) > 1 or not crawl:
        console.print("\n[bold green]✅ Ingestion complete![/bold green]")
        console.print(f"   Total URLs processed: {successful_urls}/{len(urls)}")
        console.print(f"   Total chunks stored: {total_chunks:,}")
        
        if successful_urls > 0:
            avg_chunks = total_chunks / successful_urls
            console.print(f"   Average chunks per URL: {avg_chunks:.1f}")
        
        console.print(f"   Database location: ./data/chroma_db/\n")
    
    if failed_urls:
        console.print("[yellow]⚠️  Failed URLs:[/yellow]")
        for url, error in failed_urls[:10]:  # Show first 10 failures
            console.print(f"   - {url}: {error[:80]}")
        if len(failed_urls) > 10:
            console.print(f"   ... and {len(failed_urls) - 10} more failures")
        console.print()


@cli.command()
@click.argument("question", required=True)
def query(question):
    """
    Query the documentation using multi-agent collaboration.
    
    Example: python main.py query "How do I use useState hook?"
    """
    validate_api_key()
    
    console.print("\n[bold blue]🤖 Starting multi-agent collaboration...[/bold blue]\n")
    
    start_time = time.time()
    
    # Initialize vector store
    try:
        init_vector_store()
    except Exception as e:
        console.print(f"[red]Error initializing vector store: {str(e)}[/red]")
        return
    
    # Create agents (simplified to 2 agents: Retriever and Synthesizer)
    retriever_agent = create_retriever_agent()
    synthesizer_agent = create_synthesizer_agent()
    
    # Create group chat with simplified workflow
    agents = [retriever_agent, synthesizer_agent]
    groupchat = GroupChat(
        agents=agents,
        messages=[],
        max_round=4,  # Reduced from 10 - Retriever → Synthesizer → Done
        speaker_selection_method="round_robin"  # Simple round-robin: Retriever first, then Synthesizer
    )
    
    # Create manager
    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config={
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "temperature": 0.7,
        }
    )
    
    # Create user proxy to initiate conversation
    user_proxy = UserProxyAgent(
        name="user_proxy",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        code_execution_config=False
    )
    
    # Display agent activity
    agent_names = {
        "retriever_agent": "Retriever Agent",
        "synthesizer_agent": "Synthesizer Agent"
    }
    
    # Track conversation and display messages
    conversation_log = []
    
    # Start conversation
    try:
        # Initiate chat with user question
        result = user_proxy.initiate_chat(
            manager,
            message=f"User question: {question}",
            max_turns=10
        )
        
        # Display agent messages from conversation
        for msg in groupchat.messages:
            sender_name = msg.get("name", "")
            if sender_name in agent_names:
                agent_display_name = agent_names[sender_name]
                content = msg.get("content", "")
                
                # Skip if already displayed or empty
                if not content or len(content.strip()) < 10:
                    continue
                
                # Check for off-topic
                if "OFF_TOPIC" in content:
                    console.print(Panel(
                        f"[red]❌ OFF_TOPIC[/red]\n\n{content}",
                        title=f"┌─ {agent_display_name} ─",
                        border_style="red",
                        box=box.ROUNDED
                    ))
                    break
                
                # Display agent activity
                if sender_name == "router_agent":
                    if "PROCEED" in content:
                        console.print(Panel(
                            "[green]✓ Question is related to documentation[/green]\nProceeding with retrieval...",
                            title=f"┌─ {agent_display_name} ─",
                            border_style="green",
                            box=box.ROUNDED
                        ))
                elif sender_name == "retriever_agent":
                    console.print(Panel(
                        "[cyan]🔍 Searching vector database...[/cyan]\n" + content[:500] + ("..." if len(content) > 500 else ""),
                        title=f"┌─ {agent_display_name} ─",
                        border_style="cyan",
                        box=box.ROUNDED
                    ))
                elif sender_name == "analyst_agent":
                    console.print(Panel(
                        "[yellow]📊 Analyzing retrieved chunks...[/yellow]\n" + content[:500] + ("..." if len(content) > 500 else ""),
                        title=f"┌─ {agent_display_name} ─",
                        border_style="yellow",
                        box=box.ROUNDED
                    ))
                elif sender_name == "synthesizer_agent":
                    console.print(Panel(
                        "[magenta]📝 Generating comprehensive answer...[/magenta]",
                        title=f"┌─ {agent_display_name} ─",
                        border_style="magenta",
                        box=box.ROUNDED
                    ))
        
        # Extract final answer from synthesizer
        final_answer = None
        for msg in reversed(groupchat.messages):
            if msg.get("name") == "synthesizer_agent":
                final_answer = msg.get("content", "")
                break
        
        # If no synthesizer message, use last agent message
        if not final_answer and groupchat.messages:
            # Find last non-manager message
            for msg in reversed(groupchat.messages):
                if msg.get("name") != "group_chat_manager" and msg.get("name") != "user_proxy":
                    final_answer = msg.get("content", "")
                    break
        
        # Display final answer
        console.print("\n" + "━" * 50 + "\n")
        
        if final_answer:
            # Check if it's an off-topic response
            if "OFF_TOPIC" in final_answer:
                console.print(Markdown(final_answer))
                console.print("\n[bold yellow]💡 Tip:[/bold yellow] Use 'python main.py ingest <url>' to add documentation first.\n")
            else:
                console.print("[bold green]📖 ANSWER:[/bold green]\n")
                console.print(Markdown(final_answer))
        else:
            console.print("[yellow]⚠️  No answer generated. Please try again.[/yellow]")
        
        console.print("\n" + "━" * 50)
        
        elapsed_time = time.time() - start_time
        console.print(f"\n[dim]✨ Answered in {elapsed_time:.1f} seconds[/dim]\n")
        
    except Exception as e:
        console.print(f"\n[red]Error during query: {str(e)}[/red]\n")
        logging.error(f"Query error: {str(e)}")


if __name__ == "__main__":
    cli()
