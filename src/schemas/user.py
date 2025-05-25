from pydantic import BaseModel, EmailStr
from typing import Optional

class UserBase(BaseModel):
    name: str
    email: EmailStr

class UserCreate(UserBase):
    role: Optional[str] = "regular"

class UserOut(UserBase):
    id: int
    role: str


    class config:
        orm_mode = True