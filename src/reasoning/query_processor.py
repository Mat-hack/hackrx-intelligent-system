# src/reasoning/query_processor.py
# HackRx 6.0 - Production-Ready Query Processing Engine with Insurance Domain Expertise

import asyncio
import re
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import json

from ..utils.config import get_settings
from ..utils.logger import get_logger, log_performance_metric
from ..utils.helpers import clean_text, extract_numbers_from_text, create_prompt_template
from ..core.document_processor import DocumentProcessor, ProcessedDocument
from ..core.embeddings import get_embedding_generator
from ..core.vector_store import get_vector_store, SearchResult
from ..core.llm_handler import get_llm_handler, LLMProvider

logger = get_logger(__name__)


class QueryType(Enum):
    COVERAGE_CHECK = "coverage_check"
    ELIGIBILITY = "eligibility" 
    CONDITIONS = "conditions"
    BENEFITS = "benefits"
    EXCLUSIONS = "exclusions"
    WAITING_PERIOD = "waiting_period"
    GENERAL = "general"


@dataclass
class QueryAnalysis:
    """Analysis of a user query"""
    original_query: str
    query_type: QueryType
    entities: Dict[str, Any]
    intent: str
    keywords: List[str]
    confidence: float
    
    def __post_init__(self):
        if not self.entities:
            self.entities = {}
        if not self.keywords:
            self.keywords = []


@dataclass
class AnswerResult:
    """Result of query processing"""
    question: str
    answer: str
    confidence: float
    reasoning: str
    sources: List[Dict[str, Any]]
    query_analysis: QueryAnalysis
    processing_time: float


class QueryProcessor:
    """
    Production-ready query processing engine with insurance domain expertise
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.document_processor = DocumentProcessor()
        self.current_document = None
        self.document_cache = {}
        
        # Enhanced query patterns with insurance domain focus
        self.query_patterns = {
            QueryType.WAITING_PERIOD: [
                r"waiting.*period", r"wait.*time", r"months.*wait", r"days.*wait", 
                r"before.*covered", r"period.*before", r"how.*long.*wait",
                r"when.*covered", r"time.*before", r"wait.*cover"
            ],
            QueryType.COVERAGE_CHECK: [
                r"does.*cover", r"is.*covered", r"cover.*surgery", r"cover.*treatment",
                r"covered.*condition", r"policy.*cover", r"what.*covered", r"coverage.*for",
                r"does.*policy.*include", r"is.*included"
            ],
            QueryType.EXCLUSIONS: [
                r"exclusion", r"excluded", r"not.*covered", r"except", r"limitation",
                r"what.*not.*cover", r"does.*not.*cover", r"not.*include"
            ],
            QueryType.ELIGIBILITY: [
                r"eligible", r"qualify", r"age.*limit", r"who.*can", r"requirements"
            ],
            QueryType.CONDITIONS: [
                r"condition", r"requirement", r"terms", r"provided.*that", r"subject.*to"
            ],
            QueryType.BENEFITS: [
                r"benefit", r"limit", r"maximum", r"sum.*insured", r"amount"
            ]
        }
        
        # Insurance domain exclusion keywords
        self.exclusion_indicators = [
            "exclusion", "excluded", "not covered", "shall not", "except", 
            "limitation", "does not cover", "not include", "not applicable"
        ]
        
        # Coverage/inclusion indicators
        self.inclusion_indicators = [
            "coverage", "covered", "shall cover", "indemnify", "benefit", 
            "include", "cover", "shall include", "reimburse"
        ]
    
    async def process_document_queries(self, document_url: str, questions: List[str]) -> List[str]:
        """Process multiple queries with enhanced accuracy"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            logger.info(f"Processing {len(questions)} queries with production-ready engine")
            
            # Process document if not cached
            processed_doc = await self._get_or_process_document(document_url)
            
            # Process each question with enhanced logic
            answers = []
            for i, question in enumerate(questions):
                logger.info(f"Processing question {i+1}/{len(questions)}: {question[:50]}...")
                
                try:
                    answer_result = await self._process_single_query_enhanced(question, processed_doc)
                    answers.append(answer_result.answer)
                    
                    logger.info(f"✅ Question {i+1} answered (confidence: {answer_result.confidence:.2f})")
                    
                except Exception as e:
                    logger.error(f"❌ Failed to process question {i+1}: {e}")
                    answers.append(f"I couldn't process this question due to an internal error.")
            
            processing_time = asyncio.get_event_loop().time() - start_time
            log_performance_metric("production_document_queries", processing_time, len(questions))
            
            logger.info(f"✅ Processed {len(questions)} queries in {processing_time:.2f}s")
            return answers
            
        except Exception as e:
            processing_time = asyncio.get_event_loop().time() - start_time
            logger.error(f"❌ Production query processing failed after {processing_time:.2f}s: {e}")
            raise RuntimeError(f"Failed to process document queries: {e}")
    
    async def _get_or_process_document(self, document_url: str) -> ProcessedDocument:
        """Get document from cache or process it"""
        if document_url in self.document_cache:
            logger.info("Using cached document")
            return self.document_cache[document_url]
        
        logger.info("Processing new document")
        processed_doc = await self.document_processor.process_document_url(document_url)
        
        # Generate embeddings
        embedding_generator = await get_embedding_generator()
        embeddings = await embedding_generator.generate_document_embeddings(processed_doc)
        
        # Store in vector database
        vector_store = await get_vector_store()
        await vector_store.clear()
        await vector_store.add_embeddings(embeddings, processed_doc.document_hash)
        
        # Cache the processed document
        self.document_cache[document_url] = processed_doc
        self.current_document = processed_doc
        
        logger.info(f"✅ Document processed: {len(embeddings)} embeddings created")
        return processed_doc
    
    async def _process_single_query_enhanced(self, question: str, processed_doc: ProcessedDocument) -> AnswerResult:
        """Enhanced single query processing with insurance domain expertise"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            # Enhanced query analysis
            query_analysis = await self._analyze_query_with_llm(question)
            logger.debug(f"Enhanced analysis: {query_analysis.query_type.value}, confidence: {query_analysis.confidence}")
            
            # Smart content search with domain awareness
            relevant_chunks = await self._smart_domain_search(question, query_analysis)
            
            if not relevant_chunks:
                logger.warning("No relevant content found")
                return AnswerResult(
                    question=question,
                    answer="I couldn't find relevant information in the document to answer this question.",
                    confidence=0.0,
                    reasoning="No relevant content found in document search.",
                    sources=[],
                    query_analysis=query_analysis,
                    processing_time=asyncio.get_event_loop().time() - start_time
                )
            
            # Generate answer with insurance domain expertise
            answer, reasoning, confidence = await self._generate_domain_expert_answer(
                question, query_analysis, relevant_chunks, processed_doc
            )
            
            # Create source references
            sources = [
                {
                    "text": chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text,
                    "page": chunk.page_number,
                    "similarity_score": chunk.score,
                    "chunk_index": chunk.chunk_index,
                    "section_type": self._identify_section_type(chunk.text)
                }
                for chunk in relevant_chunks[:3]
            ]
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            return AnswerResult(
                question=question,
                answer=answer,
                confidence=confidence,
                reasoning=reasoning,
                sources=sources,
                query_analysis=query_analysis,
                processing_time=processing_time
            )
            
        except Exception as e:
            processing_time = asyncio.get_event_loop().time() - start_time
            logger.error(f"Enhanced query processing failed after {processing_time:.2f}s: {e}")
            raise
    
    async def _analyze_query_enhanced(self, question: str) -> QueryAnalysis:
        """Enhanced query analysis with better classification"""
        question_lower = question.lower()
        
        # Enhanced classification with insurance domain priority
        query_type = QueryType.GENERAL
        max_confidence = 0.0
        
        # Priority order for insurance domain
        priority_types = [
            QueryType.WAITING_PERIOD,
            QueryType.EXCLUSIONS,
            QueryType.COVERAGE_CHECK,
            QueryType.BENEFITS,
            QueryType.CONDITIONS,
            QueryType.ELIGIBILITY
        ]
        
        for qtype in priority_types:
            if qtype in self.query_patterns:
                matches = sum(1 for pattern in self.query_patterns[qtype] 
                             if re.search(pattern, question_lower))
                confidence = matches / len(self.query_patterns[qtype])
                
                if confidence > max_confidence:
                    max_confidence = confidence
                    query_type = qtype
                    
                # Strong match early break
                if confidence > 0.6:
                    break
        
        # Extract enhanced entities
        entities = self._extract_enhanced_entities(question)
        
        # Extract keywords
        keywords = re.findall(r'\b[a-zA-Z]{3,}\b', question_lower)
        keywords = [word for word in keywords if word not in 
                   ['the', 'and', 'for', 'this', 'that', 'what', 'how', 'does', 'are', 'any']]
        
        return QueryAnalysis(
            original_query=question,
            query_type=query_type,
            entities=entities,
            intent=self._determine_intent_enhanced(question, query_type),
            keywords=keywords[:10],
            confidence=max_confidence
        )
    
    def _extract_enhanced_entities(self, question: str) -> Dict[str, Any]:
        """Extract domain-specific entities"""
        entities = {}
        question_lower = question.lower()
        
        # Age extraction
        numbers = extract_numbers_from_text(question)
        for num in numbers:
            if 18 <= num <= 100:
                entities["age"] = int(num)
                break
        
        # Medical/insurance terms
        medical_terms = [
            "surgery", "treatment", "operation", "procedure", "therapy",
            "knee", "hip", "heart", "eye", "cataract", "maternity", "pregnancy",
            "pre-existing", "ped", "hernia", "cancer", "diabetes"
        ]
        entities["medical_terms"] = [term for term in medical_terms if term in question_lower]
        
        # Insurance-specific terms
        insurance_terms = [
            "premium", "deductible", "copay", "coverage", "benefit", "claim",
            "policy", "exclusion", "waiting period", "grace period"
        ]
        entities["insurance_terms"] = [term for term in insurance_terms if term in question_lower]
        
        # Time periods
        time_patterns = [
            (r"(\d+)\s*month", "months"),
            (r"(\d+)\s*year", "years"), 
            (r"(\d+)\s*day", "days")
        ]
        
        for pattern, unit in time_patterns:
            match = re.search(pattern, question_lower)
            if match:
                entities["time_period"] = {"value": int(match.group(1)), "unit": unit}
                break
        
        return entities
    
    def _determine_intent_enhanced(self, question: str, query_type: QueryType) -> str:
        """Enhanced intent determination"""
        question_lower = question.lower()
        
        if query_type == QueryType.COVERAGE_CHECK:
            return "coverage_verification"
        elif query_type == QueryType.WAITING_PERIOD:
            return "timing_information"
        elif query_type == QueryType.EXCLUSIONS:
            return "exclusion_verification"
        elif "what" in question_lower:
            return "information_request"
        elif "does" in question_lower or "is" in question_lower:
            return "yes_no_question"
        elif "how" in question_lower:
            return "process_question"
        else:
            return "general_inquiry"
    
    async def _smart_domain_search(self, question: str, query_analysis: QueryAnalysis) -> List[SearchResult]:
        """Smart search with domain awareness"""
        try:
            # Generate query embedding
            embedding_generator = await get_embedding_generator()
            query_embedding = await embedding_generator.generate_query_embedding(question)
            
            # Perform enhanced hybrid search
            vector_store = await get_vector_store()
            search_results = await vector_store.hybrid_search(
                query_embedding=query_embedding,
                query_text=question,
                top_k=min(25, self.settings.top_k_results * 5)  # Get more candidates
            )
            
            # Apply smart domain-aware filtering
            filtered_results = self._apply_domain_expert_filtering(
                search_results, query_analysis, question
            )
            
            logger.info(f"Domain search found {len(filtered_results)} relevant chunks")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Domain search failed: {e}")
            return []
    
    def _apply_domain_expert_filtering(self, results: List[SearchResult], 
                                     query_analysis: QueryAnalysis, question: str) -> List[SearchResult]:
        """
        Apply domain expert filtering using semantic section types and keyword matching,
        making the logic robust for documents with varying structures.
        """
        scored_results = []
        
        # Extract key medical terms from the query for targeted boosting
        medical_terms_in_query = query_analysis.entities.get("medical_terms", [])

        for result in results:
            text_lower = result.text.lower()
            score = result.score
            
            # 1. Identify the semantic type of the current text chunk using our improved function
            section_type = self._identify_section_type(result.text)
            
            # 2. Apply contextual boosts based on the question type and chunk's section type
            # CRITICAL RULE: If asking about coverage, prioritize finding the relevant EXCLUSION clause.
            # This is the most common way insurance policies are written.
            if query_analysis.query_type == QueryType.COVERAGE_CHECK and section_type == "EXCLUSION":
                score += 3.0  # Massive boost for finding a relevant exclusion for a coverage question

            # General boost for chunks where the section type matches the query type
            elif query_analysis.query_type.value.upper() == section_type:
                 score += 1.5 # Strong boost for direct matches (e.g., waiting period question finds waiting period chunk)

            # 3. Apply specific keyword-based boosts for higher relevance
            # If the chunk contains the specific medical term from the question (e.g., "cataract"), it's highly relevant.
            found_specific_term = False
            for term in medical_terms_in_query:
                if term in text_lower:
                    score += 2.0  # Major boost if the specific condition/treatment is mentioned
                    found_specific_term = True
                    
            # If we found the specific medical term inside an EXCLUSION chunk, it's almost certainly the answer.
            if found_specific_term and section_type == "EXCLUSION":
                score += 2.0 # Extra massive boost for finding the *exact* exclusion clause
            
            result.score = score
            scored_results.append(result)

        # Sort by the new, enhanced score
        scored_results.sort(key=lambda x: x.score, reverse=True)
        
        # Return the top N results which now have a much better relevance ranking
        return scored_results[:10]
    
    def _identify_section_type(self, text: str) -> str:
        """
        Identifies the type of policy section based on semantic keywords instead of hardcoded section numbers.
        This makes the logic more robust for documents with different structures.
        """
        text_lower = text.lower()

        # Define keywords for each section type to make identification more robust
        waiting_period_keywords = ["waiting period", "wait for", "months before", "days before", "period of time"]
        definition_keywords = ["definition", "means", "shall mean", "is defined as", "refers to"]

        # Calculate how many keywords from each category appear in the text
        exclusion_count = sum(1 for keyword in self.exclusion_indicators if keyword in text_lower)
        inclusion_count = sum(1 for keyword in self.inclusion_indicators if keyword in text_lower)
        waiting_count = sum(1 for keyword in waiting_period_keywords if keyword in text_lower)
        definition_count = sum(1 for keyword in definition_keywords if keyword in text_lower)

        # Use a prioritized check. Exclusions and waiting periods are often very distinct.
        # A section is an EXCLUSION if it has at least 2 exclusion words and more exclusion than inclusion words.
        if exclusion_count >= 2 and exclusion_count > inclusion_count:
            return "EXCLUSION"
        
        # A section is a WAITING_PERIOD if it contains specific waiting-related terms.
        if waiting_count >= 1:
            return "WAITING_PERIOD"
            
        # A section is COVERAGE if it has at least 2 inclusion words and more inclusion than exclusion words.
        if inclusion_count >= 2 and inclusion_count > exclusion_count:
            return "COVERAGE"
            
        # A section is a DEFINITION if it contains at least 2 definition-related terms.
        if definition_count >= 2:
            return "DEFINITION"

        # If none of the above conditions are met, classify it as a general section.
        return "GENERAL"

    async def _analyze_query_with_llm(self, question: str) -> QueryAnalysis:
        """
        Analyzes a user query using a fast LLM (Groq) for robust classification and entity extraction.
        Falls back to the regex-based method if the LLM call fails.
        """
        try:
            # 1. Get a reference to the llm_handler
            llm_handler = await get_llm_handler()
            
            # 2. Define the precise JSON output format and possible query types for the LLM
            query_types_str = ", ".join([f'"{qt.value}"' for qt in QueryType])
            json_schema = f"""{{
  "query_type": "One of [{query_types_str}]",
  "entities": {{
    "medical_terms": ["list of specific medical conditions or treatments mentioned"],
    "insurance_terms": ["list of specific insurance terms like 'premium' or 'deductible'"]
  }},
  "keywords": ["list of 5-7 most important keywords from the question"]
}}"""

            # 3. Create a precise system prompt for the LLM
            system_prompt = f"""You are an expert at analyzing user questions about insurance policies. Your task is to classify the user's question and extract key entities. You must respond with a valid JSON object that strictly follows this schema:

{json_schema}

Analyze the user's question and provide ONLY the JSON output. Do not include any other text, explanation, or markdown formatting.
"""

            # 4. Call the fast LLM (Groq) with a low temperature for consistent classification
            response = await llm_handler.generate_response(
                prompt=question,
                system_prompt=system_prompt,
                preferred_provider=LLMProvider.GROQ,
                temperature=0.0,
                json_mode=True
            )

            if not response.success or not response.content:
                raise ValueError("LLM analysis failed to produce content.")

            # 5. Parse the LLM's JSON response
            analysis_data = json.loads(response.content)

            # Validate the response and create the QueryAnalysis object
            query_type_str = analysis_data.get("query_type")
            try:
                query_type = QueryType(query_type_str)
            except ValueError:
                logger.warning(f"LLM returned invalid query_type: '{query_type_str}'. Defaulting to GENERAL.")
                query_type = QueryType.GENERAL

            entities = analysis_data.get("entities", {})
            keywords = analysis_data.get("keywords", [])
            intent = self._determine_intent_enhanced(question, query_type)
            
            return QueryAnalysis(
                original_query=question,
                query_type=query_type,
                entities=entities,
                intent=intent,
                keywords=keywords,
                confidence=0.9 # High confidence as it's LLM-based
            )

        except Exception as e:
            logger.error(f"LLM-based query analysis failed: {e}. Falling back to regex method.")
            # Fallback to the old, reliable regex method in case the LLM fails
            return await self._analyze_query_enhanced(question)
    
    async def _generate_domain_expert_answer(self, question: str, query_analysis: QueryAnalysis,
                                         relevant_chunks: List[SearchResult], 
                                         processed_doc: ProcessedDocument) -> Tuple[str, str, float]:
        """Generate answer with insurance domain expertise using generalized logic."""
        try:
            # 1. Organize context with clear section identification, including definitions
            definition_contexts = []
            exclusion_contexts = []
            coverage_contexts = []
            waiting_contexts = []
            general_contexts = []
            
            for i, chunk in enumerate(relevant_chunks[:8]):  # Use top 8 chunks
                page_info = f" (Page {chunk.page_number})" if chunk.page_number else ""
                section_type = self._identify_section_type(chunk.text)
                
                formatted_context = f"{section_type} Context {i+1}{page_info}:\n{chunk.text}"
                
                # Categorize for proper ordering
                if section_type == "DEFINITION":
                    definition_contexts.append(formatted_context)
                elif section_type == "EXCLUSION":
                    exclusion_contexts.append(formatted_context)
                elif section_type == "COVERAGE":
                    coverage_contexts.append(formatted_context)
                elif section_type == "WAITING_PERIOD":
                    waiting_contexts.append(formatted_context)
                else:
                    general_contexts.append(formatted_context)
            
            # 2. Order contexts by importance for the query type (always lead with definitions)
            if query_analysis.query_type == QueryType.COVERAGE_CHECK:
                # For coverage questions, show exclusions FIRST after definitions
                all_contexts = definition_contexts + exclusion_contexts + coverage_contexts + waiting_contexts + general_contexts
            elif query_analysis.query_type == QueryType.WAITING_PERIOD:
                # For waiting period questions, show waiting periods first after definitions
                all_contexts = definition_contexts + waiting_contexts + coverage_contexts + exclusion_contexts + general_contexts
            else:
                # Default order
                all_contexts = definition_contexts + coverage_contexts + exclusion_contexts + waiting_contexts + general_contexts
            
            context = "\n\n".join(all_contexts)
            
            # 3. Create a more robust, generalized domain expert system prompt
            system_prompt = f"""You are a senior insurance policy expert. Your task is to analyze the provided context from a policy document and answer the user's question with extreme accuracy.

CRITICAL ANALYSIS RULES:

1. **Prioritize Exclusions**: For any question about coverage (e.g., "is X covered?"), you MUST FIRST look for evidence in EXCLUSION contexts. If the item is mentioned as an exclusion, the answer is definitively "No," and you should cite the exclusion clause. Only if it is NOT in the exclusions should you look for it in COVERAGE contexts.

2. **Be Direct and Factual**:
   - Start answers to yes/no questions with "Yes" or "No."
   - Base your entire answer ONLY on the information provided in the context.
   - Cite the relevant section type (e.g., "as stated in the EXCLUSION context...").

3. **Handle Uncertainty (VERY IMPORTANT)**:
   - If the provided context is ambiguous, contradictory, or does not contain the information needed to answer the question, you MUST state that the information is not available in the provided text.
   - DO NOT make assumptions or try to guess the answer. It is better to say "I cannot determine from the context" than to give a wrong answer.

4. **Focus on the Goal**:
   - The user's question type is: {query_analysis.query_type.value.upper()}
   - The user's intent is: {query_analysis.intent}
   - Prioritize accuracy and clarity over verbosity."""

            # 4. Create an enhanced user prompt that is also generalized
            user_prompt = create_prompt_template(
                """As a senior insurance expert, analyze this policy document context and answer the question accurately based on the rules provided.

QUESTION: {question}

POLICY DOCUMENT CONTEXT (ordered by relevance):
{context}

EXPERT ANALYSIS INSTRUCTIONS:
- Follow all CRITICAL ANALYSIS RULES provided to you.
- For coverage questions, remember to check EXCLUSION contexts first.
- For waiting period questions, look for specific time periods mentioned.
- Be direct and do not include conversational fluff.

PROVIDE A CLEAR, EXPERT ANSWER:""",
                question=question,
                context=context
            )
            
            # 5. Generate response (the rest of the function remains the same)
            llm_handler = await get_llm_handler()
            
            response = await llm_handler.generate_response(
                prompt=user_prompt,
                system_prompt=system_prompt,
                preferred_provider=LLMProvider.GEMINI,
                temperature=0.01,  # Extremely low for maximum accuracy
                max_tokens=500
            )
            
            if not response.success:
                raise RuntimeError(f"LLM response failed: {response.error}")
            
            answer = response.content.strip()
            
            # Generate reasoning
            reasoning = self._generate_expert_reasoning(query_analysis, relevant_chunks, response)
            
            # Calculate confidence with domain awareness
            confidence = self._calculate_domain_confidence(relevant_chunks, response, answer, query_analysis)
            
            logger.info(f"Generated domain expert answer with confidence {confidence:.2f}")
            return answer, reasoning, confidence
            
        except Exception as e:
            logger.error(f"Domain expert answer generation failed: {e}")
            return (
                "I encountered an error while analyzing this policy document. Please try again.",
                f"Error in domain expert analysis: {str(e)}",
                0.0
            )
    
    def _generate_expert_reasoning(self, query_analysis: QueryAnalysis, 
                                 relevant_chunks: List[SearchResult], llm_response) -> str:
        """Generate expert-level reasoning explanation"""
        reasoning_parts = [
            f"Query Type: {query_analysis.query_type.value}",
            f"Domain Intent: {query_analysis.intent}",
            f"Sections Analyzed: {len(relevant_chunks)}",
        ]
        
        # Add section type analysis
        section_types = [self._identify_section_type(chunk.text) for chunk in relevant_chunks[:3]]
        unique_sections = list(set(section_types))
        reasoning_parts.append(f"Section Types: {', '.join(unique_sections)}")
        
        if relevant_chunks:
            top_sources = [f"Page {chunk.page_number}" for chunk in relevant_chunks[:2] if chunk.page_number]
            if top_sources:
                reasoning_parts.append(f"Primary Sources: {', '.join(top_sources)}")
        
        reasoning_parts.append(f"LLM Provider: {llm_response.provider.value}")
        reasoning_parts.append(f"Processing Time: {llm_response.response_time:.2f}s")
        
        return " | ".join(reasoning_parts)
    
    def _calculate_domain_confidence(self, relevant_chunks: List[SearchResult], 
                                     llm_response, answer: str, query_analysis: QueryAnalysis) -> float:
        """Calculate confidence with generalized domain awareness."""
        confidence_factors = []
        
        # Factor 1: Search result quality (average score of retrieved chunks)
        if relevant_chunks:
            # Normalize the score as our boosting can push it > 1.0
            max_score = max(chunk.score for chunk in relevant_chunks) if relevant_chunks else 1.0
            avg_similarity = sum(chunk.score for chunk in relevant_chunks) / len(relevant_chunks) / max(max_score, 1.0)
            confidence_factors.append(min(avg_similarity, 1.0))
        else:
            confidence_factors.append(0.0)
        
        # Factor 2: Section type alignment (did we find the right type of section?)
        section_alignment = 0.8 # Start with a base score
        if query_analysis.query_type == QueryType.COVERAGE_CHECK:
            has_exclusion_context = any(self._identify_section_type(chunk.text) == "EXCLUSION" for chunk in relevant_chunks[:3])
            if has_exclusion_context:
                section_alignment = 1.2  # Boost confidence when we found relevant exclusions
        confidence_factors.append(min(section_alignment, 1.0))
        
        # Factor 3: Answer specificity (does the answer sound confident and cite sources?)
        specificity_factor = 1.0
        answer_lower = answer.lower()
        if "as stated in the" in answer_lower or "according to the" in answer_lower:
            specificity_factor = 1.2
        if "not covered" in answer_lower and "exclusion" in answer_lower:
            specificity_factor = 1.4 # High confidence for proper exclusion identification
        confidence_factors.append(min(specificity_factor, 1.0))
        
        # Factor 4: LLM success
        llm_factor = 1.0 if llm_response.success else 0.0
        confidence_factors.append(llm_factor)
        
        # Factor 5: Answer clarity (penalize contradictions or uncertainty)
        clarity_factor = 1.0
        if "however" in answer_lower and "not covered" in answer_lower:
            clarity_factor = 0.7  # Reduce confidence for potential contradictions
        if "not available in the provided text" in answer_lower:
             clarity_factor = 0.5 # Lower confidence if the answer wasn't found
        confidence_factors.append(clarity_factor)
        
        # Calculate weighted average
        weights = [0.4, 0.2, 0.2, 0.1, 0.1]
        weighted_confidence = sum(factor * weight for factor, weight in zip(confidence_factors, weights))
        
        return min(max(weighted_confidence, 0.0), 1.0)
    
    async def cleanup(self):
        """Cleanup query processor resources"""
        logger.info("Cleaning up production query processor resources")
        self.document_cache.clear()
        self.current_document = None
        logger.info("✅ Production query processor cleanup completed")
