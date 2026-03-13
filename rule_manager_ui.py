import streamlit as st
import os
import sys
import uuid
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(os.getcwd())
load_dotenv()

# Guard to prevent running with 'python script.py' instead of 'streamlit run script.py'
if not st.runtime.exists():
    import sys
    print("\n" + "="*60)
    print("  ❌ ERROR: This script must be run using Streamlit.")
    print("  Please use: streamlit run rule_manager_ui.py")
    print("="*60 + "\n")
    sys.exit(1)

from sentence_transformers import SentenceTransformer
from v5_1.database import get_engine_and_session
from v5_1.models import PlaybookRule, MemoryEmbedding, SystemConfig

DB_URL = "postgresql://postgres:mysecretpassword@localhost:5432/ace_playbook_v5"

st.set_page_config(page_title="ACE V5.1 Expert Rule Manager", layout="wide")

@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_db_session():
    engine, session = get_engine_and_session(DB_URL)
    return session

session = get_db_session()
embedder = get_embedder()

st.title("📖 ACE V5.1 — Expert Rule Manager")
st.markdown("Intuitive UI for Experts to evaluate, refine, and manipulate AI system Rules.")

# ===========================
# Global Controls (Mode GT / NO_GT)
# ===========================

def load_run_mode():
    try:
        cfg = session.query(SystemConfig).filter_by(key="run_mode").first()
        if cfg and cfg.value in ["gt", "no_gt"]:
            return cfg.value
    except Exception:
        session.rollback()
    return "gt"

def save_run_mode(mode_value: str):
    try:
        cfg = session.query(SystemConfig).filter_by(key="run_mode").first()
        if cfg is None:
            cfg = SystemConfig(key="run_mode", value=mode_value)
            session.add(cfg)
        else:
            cfg.value = mode_value
        session.commit()
    except Exception as e:
        session.rollback()
        st.error(f"Failed to update run mode in DB: {e}")

st.sidebar.title("Global Controls")
current_mode = load_run_mode()
mode_label = "WITH_GT (Offline Training)" if current_mode == "gt" else "NO_GT (Online / Inference)"
st.sidebar.markdown(f"**Current RUN_MODE:** {mode_label}")

selected_mode = st.sidebar.radio(
    "Select Global RUN_MODE",
    options=["gt", "no_gt"],
    format_func=lambda m: "WITH_GT (Offline Training)" if m == "gt" else "NO_GT (Online / Inference)",
    index=0 if current_mode == "gt" else 1,
)

if st.sidebar.button("💾 Save RUN_MODE"):
    save_run_mode(selected_mode)
    st.sidebar.success(f"RUN_MODE updated to: {'WITH_GT' if selected_mode == 'gt' else 'NO_GT'}")

st.sidebar.markdown("---")
menu = st.sidebar.radio("Menu", ["Rule List", "Add New Rule", "Revive Quarantined Rules"])

def fetch_rules(include_pruned=True):
    try:
        query = session.query(PlaybookRule).order_by(PlaybookRule.created_date)
        if not include_pruned:
            query = query.filter(~PlaybookRule.lifecycle_status.in_(['pruned', 'quarantine']))
        return query.all()
    except Exception as e:
        session.rollback()
        st.error(f"Database connection recovered from error. Please refresh the page.")
        return []

if menu == "Rule List":
    rules = fetch_rules(include_pruned=True)
    if not rules:
        st.info("Database is empty — no rules found.")
    else:
        # Prepare Dataframe for quick view
        data = []
        for r in rules:
            total = r.helpful_score + r.harmful_score
            rate = f"{r.helpful_score/total:.0%}" if total > 0 else "N/A"
            status_icon = {
                'incubation': '🟡 incubation',
                'quarantine': '🛑 quarantine',
                'high-trust': '🟢 high-trust',
                'truth': '🔒 truth',
                'pruned': '🔴 pruned', # keeping for legacy/fallback
                'expert-curated': '👨‍🔬 expert-curated'
            }.get(r.lifecycle_status, f'❓ {r.lifecycle_status}')
            
            data.append({
                "ID": str(r.rule_id),
                "Status": status_icon,
                "Helpful": r.helpful_score,
                "Harmful": r.harmful_score,
                "Rate": rate,
                "Content Preview": r.raw_content[:90] + "...",
                "Expert Note": r.expert_note if r.expert_note else ""
            })
        
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True)
        
        st.subheader("🛠️ Rule Detail Management")
        selected_id = st.selectbox("Select Rule ID to view/edit:", [r["ID"] for r in data])
        selected_rule = session.query(PlaybookRule).filter_by(rule_id=uuid.UUID(selected_id)).first()
        
        if selected_rule:
            with st.form("edit_rule_form"):
                col1, col2, col3 = st.columns(3)
                
                status_options = ['incubation', 'high-trust', 'truth', 'quarantine', 'pruned', 'expert-curated']
                current_index = status_options.index(selected_rule.lifecycle_status) if selected_rule.lifecycle_status in status_options else 0
                
                new_status = col1.selectbox("Status", status_options, index=current_index)
                col2.text_input("Helpful Score", selected_rule.helpful_score, disabled=True)
                col3.text_input("Harmful Score", selected_rule.harmful_score, disabled=True)
                
                new_content = st.text_area("Rule Content", selected_rule.raw_content, height=150)
                new_note = st.text_input("Expert Note", selected_rule.expert_note if selected_rule.expert_note else "")
                
                submitted = st.form_submit_button("Save Changes (Content & Status)")
                if submitted:
                    if new_status == 'truth' and not selected_rule.is_locked:
                        selected_rule.is_locked = True
                    elif new_status != 'truth' and selected_rule.is_locked:
                        selected_rule.is_locked = False
                    
                    content_changed = (new_content != selected_rule.raw_content)
                    
                    selected_rule.raw_content = new_content
                    selected_rule.expert_note = new_note
                    selected_rule.lifecycle_status = new_status
                    selected_rule.updated_date = datetime.utcnow()
                    
                    if content_changed:
                        # Re-embed
                        session.query(MemoryEmbedding).filter(MemoryEmbedding.rule_id == selected_rule.rule_id).delete()
                        vector = embedder.encode(new_content).tolist()
                        mem = MemoryEmbedding(
                            rule_id=selected_rule.rule_id,
                            granularity_level="raw",
                            chunk_text=new_content,
                            embedding=vector
                        )
                        session.add(mem)
                        selected_rule.helpful_score = 0
                        selected_rule.harmful_score = 0
                        st.success("Rule updated, re-embedded, and scores reset (due to content change)!")
                    else:
                        st.success("Expert note and status updated (content unchanged)!")
                    
                    session.commit()
                    st.rerun()

            st.write("---")
            if st.button("🗑️ Delete Permanently (Cannot Undo)", type="primary"):
                session.query(MemoryEmbedding).filter(MemoryEmbedding.rule_id == selected_rule.rule_id).delete()
                session.delete(selected_rule)
                session.commit()
                st.success("Rule permanently deleted!")
                st.rerun()

elif menu == "Add New Rule":
    st.subheader("➕ Add New Expert Rule")
    with st.form("add_expert_rule_form"):
        new_content = st.text_area("Rule content (1-3 sentences, abstract, no specific numbers)", height=150)
        new_note = st.text_input("Expert Note (Reason, author...)")
        new_category = st.text_input("Category (general/finance/tax/equity)", "general")
        
        submitted = st.form_submit_button("Add New Rule")
        if submitted:
            if len(new_content) < 10:
                st.error("Content is too short!")
            else:
                rule = PlaybookRule(
                    raw_content=new_content,
                    topic_category=new_category,
                    lifecycle_status="expert-curated",
                    expert_note=new_note if new_note else None,
                    helpful_score=0,
                    harmful_score=0
                )
                session.add(rule)
                session.flush()
                
                vector = embedder.encode(new_content).tolist()
                mem = MemoryEmbedding(
                    rule_id=rule.rule_id,
                    granularity_level="raw",
                    chunk_text=new_content,
                    embedding=vector
                )
                session.add(mem)
                session.commit()
                st.success(f"Successfully added! Rule is now 'expert-curated'. Rule ID: {rule.rule_id}")

elif menu == "Revive Quarantined Rules":
    st.subheader("♻️ Revive Quarantined Rules")
    st.write("Rules in quarantine are serving a penalty (EV <= 0) and will be permanently deleted after 3 strikes.")
    try:
        quarantined_rules = session.query(PlaybookRule).filter_by(lifecycle_status='quarantine').all()
        if not quarantined_rules:
            st.info("No rules are currently in quarantine.")
        else:
            for r in quarantined_rules:
                with st.expander(f"Rule {r.rule_id} [Strikes: {r.quarantine_strikes}/3] | {r.raw_content[:40]}..."):
                    st.write(f"**ID:** {r.rule_id}")
                    st.write(f"**Helpful / Harmful:** {r.helpful_score} / {r.harmful_score}")
                    st.write(f"**Content:** {r.raw_content}")
                    if st.button("Revive & Mark as 'expert-curated'", key=str(r.rule_id)):
                        r.lifecycle_status = 'expert-curated'
                        r.helpful_score = 0
                        r.harmful_score = 0
                        r.quarantine_strikes = 0
                        r.expert_note = "Revived by expert from quarantine status"
                        r.updated_date = datetime.utcnow()
                        session.commit()
                        st.success("Successfully revived!")
                        st.rerun()
    except Exception as e:
        session.rollback()
        st.error(f"Database error: {e}")
