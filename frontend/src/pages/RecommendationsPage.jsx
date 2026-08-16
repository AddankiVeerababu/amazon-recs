import { useEffect, useState } from "react";
import { getRecommendationSummary } from "../api/client";

export default function RecommendationsPage() {
  const [recs, setRecs] = useState([]);
  const [titles, setTitles] = useState([]);
  const [summary, setSummary] = useState("");
  const [usedFallback, setUsedFallback] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    getRecommendationSummary()
      .then((data) => {
        setRecs(data.recommended_parent_asins);
        setTitles(data.recommended_titles || data.recommended_parent_asins);
        setSummary(data.summary);
        setUsedFallback(data.used_cold_start_fallback || false);
      })
      .catch((err) => setError(err.response?.data?.detail || "Failed to load recommendations"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <p className="loading">Loading your recommendations...</p>;
  if (error) return <p className="error">{error}</p>;

  return (
    <div className="recommendations-page">
      <h2>Recommended For You</h2>
      {usedFallback && (
        <p className="fallback-note">
          You''re new here -- these are popular picks while we learn your taste.
        </p>
      )}
      {summary && <p className="llm-summary">{summary}</p>}
      <ul className="item-list">
        {recs.map((asin, i) => (
          <li key={asin}>{titles[i]}</li>
        ))}
      </ul>
    </div>
  );
}