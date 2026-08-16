import { useNavigate } from "react-router-dom";
import { signout } from "../api/client";

export default function ProfilePage({ onAuth }) {
  const navigate = useNavigate();

  async function handleSignout() {
    try {
      await signout();
      onAuth();
    } finally {
      navigate("/login");
    }
  }

  return (
    <div className="profile-page">
      <h2>Your Profile</h2>
      <p>Manage your account.</p>
      <button className="signout-button" onClick={handleSignout}>
        Sign out
      </button>
    </div>
  );
}