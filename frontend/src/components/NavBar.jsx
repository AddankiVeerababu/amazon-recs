import { Link } from "react-router-dom";

export default function NavBar() {
  return (
    <nav className="navbar">
      <Link to="/browse">Browse</Link>
      <Link to="/recommendations">For You</Link>
      <Link to="/profile">Profile</Link>
    </nav>
  );
}