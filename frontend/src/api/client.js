import axios from "axios";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

const client = axios.create({ baseURL: API_BASE });

client.interceptors.request.use((config) => {
  const token = localStorage.getItem("recs_token");
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export async function signup(email, password) {
  const { data } = await client.post("/auth/signup", { email, password });
  localStorage.setItem("recs_token", data.access_token);
  return data;
}

export async function login(email, password) {
  const { data } = await client.post("/auth/login", { email, password });
  localStorage.setItem("recs_token", data.access_token);
  return data;
}

export async function signout() {
  try {
    await client.post("/auth/signout");
  } finally {
    localStorage.removeItem("recs_token");
  }
}

export async function rateItem(parentAsin, rating) {
  const { data } = await client.post("/ratings", { parent_asin: parentAsin, rating });
  return data;
}

export async function getRecommendations(k = 10) {
  const { data } = await client.get(`/recommendations?k=${k}`);
  return data;
}

export async function getRecommendationSummary() {
  const { data } = await client.get("/recommendations/summary");
  return data;
}

export function isLoggedIn() {
  return Boolean(localStorage.getItem("recs_token"));
}

export default client;