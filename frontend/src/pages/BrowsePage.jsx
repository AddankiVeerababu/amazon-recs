import { useState, useEffect } from "react";
import { rateItem } from "../api/client";
import client from "../api/client";

export default function BrowsePage() {
  const [items, setItems] = useState([]);
  const [query, setQuery] = useState("");
  const [ratings, setRatings] = useState({});
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadPopular();
  }, []);

  function loadPopular() {
    setLoading(true);
    client
      .get("/items/popular?limit=40")
      .then((res) => setItems(res.data.items))
      .catch(() => setItems([]))
      .finally(() => setLoading(false));
  }

  function handleSearch(e) {
    e.preventDefault();
    if (!query.trim()) {
      loadPopular();
      return;
    }
    setLoading(true);
    client
      .get(`/items/search?q=${encodeURIComponent(query)}`)
      .then((res) => setItems(res.data.items))
      .catch(() => setItems([]))
      .finally(() => setLoading(false));
  }

  async function handleRate(asin, title, value) {
    setRatings((prev) => ({ ...prev, [asin]: value }));
    try {
      await rateItem(asin, value);
      setStatus(`Saved rating for ${title}`);
    } catch {
      setStatus("Failed to save rating -- try again");
    }
  }

  return (
    <div className="browse-page">
      <h2>Browse & Rate</h2>

      <form onSubmit={handleSearch} className="search-form">
        <input
          type="text"
          placeholder="Search movies by title..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button type="submit">Search</button>
        {query && (
          <button type="button" onClick={() => { setQuery(""); loadPopular(); }}>
            Clear
          </button>
        )}
      </form>

      {status && <p className="status">{status}</p>}
      {loading && <p className="loading">Loading...</p>}

      {!loading && items.length === 0 && (
        <p className="hint">No results found -- try a different search.</p>
      )}

      <ul className="item-list">
        {items.map((item) => (
          <li key={item.parent_asin} className="item-row">
            <span>{item.title}</span>
            <div className="stars">
              {[1, 2, 3, 4, 5].map((star) => (
                <button
                  key={star}
                  className={ratings[item.parent_asin] >= star ? "star filled" : "star"}
                  onClick={() => handleRate(item.parent_asin, item.title, star)}
                >
                  ★
                </button>
              ))}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}