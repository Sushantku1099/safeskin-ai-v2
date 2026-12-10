from database import engine, Base
import models

print("🗑️ Dropping old tables...")
Base.metadata.drop_all(bind=engine)

print("✨ Creating new tables with updated columns...")
Base.metadata.create_all(bind=engine)

print("✅ Database reset complete! You can now run your server.")