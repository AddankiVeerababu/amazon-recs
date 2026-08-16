import { useState, useEffect } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { isLoggedIn } from "./api/client";
import NavBar from "./components/NavBar";
import LoginPage from "./pages/LoginPage";
import SignupPage from "./pages/SignupPage";
import BrowsePage from "./pages/BrowsePage";
import RecommendationsPage from "./pages/RecommendationsPage";
import ProfilePage from "./pages/ProfilePage";

function ProtectedRoute({ loggedIn, children }) {
  return loggedIn ? children : <Navigate to="/login" replace />;
}

export default function App() {
  // Real reactive state, not a one-time function check -- fixes NavBar
  // not appearing after login (App did not re-render on route change
  // since it does not consume router context directly).
  const [loggedIn, setLoggedIn] = useState(isLoggedIn());

  useEffect(() => {
    // Re-check on every render trigger from child route changes via a
    // simple poll-on-mount pattern -- children call refreshAuth() below
    // after login/signup/signout to force this to update immediately.
  }, []);

  function refreshAuth() {
    setLoggedIn(isLoggedIn());
  }

  return (
    <BrowserRouter>
      {loggedIn && <NavBar />}
      <Routes>
        <Route path="/login" element={<LoginPage onAuth={refreshAuth} />} />
        <Route path="/signup" element={<SignupPage onAuth={refreshAuth} />} />
        <Route path="/browse" element={<ProtectedRoute loggedIn={loggedIn}><BrowsePage /></ProtectedRoute>} />
        <Route path="/recommendations" element={<ProtectedRoute loggedIn={loggedIn}><RecommendationsPage /></ProtectedRoute>} />
        <Route path="/profile" element={<ProtectedRoute loggedIn={loggedIn}><ProfilePage onAuth={refreshAuth} /></ProtectedRoute>} />
        <Route path="*" element={<Navigate to={loggedIn ? "/browse" : "/login"} replace />} />
      </Routes>
    </BrowserRouter>
  );
}