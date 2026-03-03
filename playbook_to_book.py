
import os
import re
from llm import timed_llm_call

def parse_playbook_sections(playbook_text):
    """
    Parses the playbook text into sections.
    Returns a dictionary: {section_title: [lines]}
    """
    lines = playbook_text.strip().split('\n')
    sections = {}
    current_section = "Introduction" # Default section for preamble
    sections[current_section] = []

    for line in lines:
        if line.strip().startswith("##"):
            current_section = line.strip().replace("##", "").strip()
            sections[current_section] = []
        else:
            if line.strip():
                sections[current_section].append(line)
    
    # Filter out empty sections
    # Keep sections that have content or are explicitly defined headers
    return {k: v for k, v in sections.items() if v}

def convert_section_to_chapter(section_title, section_content_lines, client, model, api_provider):
    """
    Converts a section of bullet points into a book chapter using LLM.
    """
    bullets_text = "\n".join(section_content_lines)
    
    # Skip if very short/empty
    if len(bullets_text) < 10:
        return bullets_text

    prompt = f"""
    You are an expert technical writer and editor. 
    Your task is to rewrite the following section of an "ACE Framework Playbook" into a well-structured book chapter.
    
    BOOK TITLE: {book_title if 'book_title' in locals() else 'ACE Playbook'}
    SECTION TITLE: {section_title}
    
    RAW CONTENT (Bullet points):
    {bullets_text}
    
    INSTRUCTIONS:
    1.  **Narrative Flow**: Convert the disjointed bullet points into cohesive paragraphs. Group related ideas together.
    2.  **Structure**: Use Markdown subheadings (###) to organize the chapter.
    3.  **Preserve IDs**: CRITICAL. You MUST include the technical ID (e.g., [fin-0091]) for every single point you mention. 
        -   Format: Integrate the ID into the text, e.g., "As noted in [fin-0091], ..." or at the end of the sentence "... as observed in practice [fin-0091]."
    4.  **Tone**: Professional, authoritative, and insightful.
    5.  **No Hallucinations**: Do not add information not present in the bullets. You can improve clarity and flow, but keep the core meaning.
    
    OUTPUT FORMAT:
    Return ONLY the Markdown content for the chapter. Do not include the main Title (I will add that). Start with a brief introduction to the chapter.
    """

    call_id = f"book_convert_{section_title.lower().replace(' ', '_')}"
    
    print(f"  > Converting '{section_title}' using {model}...")

    # We need to pass the correct arguments to timed_llm_call
    try:
        response, _ = timed_llm_call(
            client=client,
            api_provider=api_provider,
            model=model,
            prompt=prompt,
            role="curator", 
            call_id=call_id,
            max_tokens=4000,
            retries_on_timeout=3  # Limit retries to avoid hanging
        )
        return response
    except Exception as e:
        print(f"  ❌ Failed to convert '{section_title}': {e}. Returning raw bullets.")
        return f"### {section_title}\n\n(Conversion failed, raw content below)\n\n" + bullets_text

def convert_playbook_to_book(playbook_text, client, model, api_provider, title="The ACE Playbook: Strategies and Insights"):
    """
    Main function to convert the entire playbook into a Markdown book.
    """
    print("\n📚 STARTING PLAYBOOK TO BOOK CONVERSION...")
    sections = parse_playbook_sections(playbook_text)
    
    book_content = [f"# {title}", "", "## Table of Contents"]
    
    chapters = []
    
    # Generate TOC placeholders
    chapter_num = 1
    for title in sections.keys():
        if title == "Introduction" and not sections[title]: continue
        
        # Simple anchor generation
        anchor = title.lower().replace(" ", "-").replace("&", "").replace(",", "")
        book_content.append(f"{chapter_num}. [{title}](#{chapter_num}-{anchor})")
        chapter_num += 1
        
    book_content.append("")
    book_content.append("---")
    book_content.append("")
    
    # Process each section
    chapter_num = 1
    for title, lines in sections.items():
        if title == "Introduction" and not lines: continue
        
        chapter_content = convert_section_to_chapter(title, lines, client, model, api_provider)
        
        # Add Header with Anchor
        anchor = title.lower().replace(" ", "-").replace("&", "").replace(",", "")
        full_chapter = f"## {chapter_num}. {title} <a name='{chapter_num}-{anchor}'></a>\n\n{chapter_content}\n\n"
        chapters.append(full_chapter)
        chapter_num += 1
        
    final_book = "\n".join(book_content) + "\n".join(chapters)
    print("✅ Book conversion complete.")
    return final_book
